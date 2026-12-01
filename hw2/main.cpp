#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <gtest/gtest.h>
#include <benchmark/benchmark.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

//OpenCL ядра
const char* KERNEL_SOURCE = R"CLC(
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define HAS_FP64 1
#endif

#define DEFINE_BIN(NAME, TYPE, EXPR) \
__kernel void bin_##NAME##_##TYPE(__global const TYPE* a, __global const TYPE* b, __global TYPE* res, int n) { \
    int i = get_global_id(0); \
    if (i < n) { \
        TYPE x = a[i]; \
        TYPE y = b[i]; \
        res[i] = (EXPR); \
    } \
}

#define DEFINE_BIN_ALL(TYPE) \
DEFINE_BIN(add, TYPE, x + y) \
DEFINE_BIN(sub, TYPE, x - y) \
DEFINE_BIN(mul, TYPE, x * y) \
DEFINE_BIN(div, TYPE, x / y)

DEFINE_BIN_ALL(int)
DEFINE_BIN_ALL(float)
#ifdef HAS_FP64
DEFINE_BIN_ALL(double)
#endif

#define DEFINE_ACT(TYPE) \
__kernel void un_silu_##TYPE(__global const TYPE* a, __global TYPE* res, int n) { \
    int i = get_global_id(0); \
    if (i < n) { \
        TYPE x = a[i]; \
        res[i] = x / ((TYPE)1.0 + exp(-x)); \
    } \
} \
__kernel void un_gelu_##TYPE(__global const TYPE* a, __global TYPE* res, int n) { \
    int i = get_global_id(0); \
    if (i < n) { \
        TYPE x = a[i]; \
        TYPE u = (TYPE)0.7978845608 * (x + (TYPE)0.044715 * x * x * x); \
        res[i] = (TYPE)0.5 * x * ((TYPE)1.0 + tanh(u)); \
    } \
}

DEFINE_ACT(float)
#ifdef HAS_FP64
DEFINE_ACT(double)
#endif

#define DEFINE_REDUCE(TYPE) \
__kernel void reduce_sum_##TYPE(__global const TYPE* in, __global TYPE* out, __local TYPE* sdata, int n) { \
    int tid = get_local_id(0); \
    int gid = get_global_id(0); \
    int lsize = get_local_size(0); \
    sdata[tid] = (gid < n) ? in[gid] : (TYPE)0; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int s = lsize / 2; s > 0; s >>= 1) { \
        if (tid < s) sdata[tid] += sdata[tid + s]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (tid == 0) out[get_group_id(0)] = sdata[0]; \
}

DEFINE_REDUCE(int)
DEFINE_REDUCE(float)
#ifdef HAS_FP64
DEFINE_REDUCE(double)
#endif

#define DEFINE_MATMUL(TYPE) \
__kernel void matmul_tiled_##TYPE( \
    __global const TYPE* A, __global const TYPE* B, __global TYPE* C, \
    __local TYPE* tileA, __local TYPE* tileB, int m, int n, int k, int tile) \
{ \
    int lx = get_local_id(0), ly = get_local_id(1); \
    int col = get_global_id(0), row = get_global_id(1); \
    TYPE acc = (TYPE)0; \
    int num_tiles = (k + tile - 1) / tile; \
    for (int t = 0; t < num_tiles; t++) { \
        int a_col = t * tile + lx; \
        int b_row = t * tile + ly; \
        tileA[ly * tile + lx] = (row < m && a_col < k) ? A[row * k + a_col] : (TYPE)0; \
        tileB[ly * tile + lx] = (b_row < k && col < n) ? B[b_row * n + col] : (TYPE)0; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (int i = 0; i < tile; i++) acc += tileA[ly * tile + i] * tileB[i * tile + lx]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (row < m && col < n) C[row * n + col] = acc; \
}

DEFINE_MATMUL(int)
DEFINE_MATMUL(float)
#ifdef HAS_FP64
DEFINE_MATMUL(double)
#endif
)CLC";

//Вспомогательные функции OpenCL
void check_cl(cl_int err, const char* msg) {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (OpenCL error " + std::to_string(err) + ")");
    }
}

std::string get_dev_str(cl_device_id dev, cl_device_info param) {
    size_t sz = 0;
    clGetDeviceInfo(dev, param, 0, nullptr, &sz);
    std::string s(sz, '\0');
    if (sz > 0) clGetDeviceInfo(dev, param, sz, &s[0], nullptr);
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

size_t round_up(size_t n, size_t block) {
    return ((n + block - 1) / block) * block;
}

//загрузкf и кэширования ядер
class KernelLoader {
    cl_program program_ = nullptr;
    std::unordered_map<std::string, cl_kernel> kernels_;
public:
    KernelLoader(cl_context ctx, cl_device_id dev, const char* src) {
        cl_int err = CL_SUCCESS;
        program_ = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
        check_cl(err, "clCreateProgramWithSource");
        err = clBuildProgram(program_, 1, &dev, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t sz = 0;
            clGetProgramBuildInfo(program_, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &sz);
            std::string log(sz, '\0');
            if (sz > 0) clGetProgramBuildInfo(program_, dev, CL_PROGRAM_BUILD_LOG, sz, &log[0], nullptr);
            clReleaseProgram(program_);
            throw std::runtime_error("clBuildProgram:\n" + log);
        }
    }

    ~KernelLoader() {
        for (auto& kv : kernels_) clReleaseKernel(kv.second);
        if (program_) clReleaseProgram(program_);
    }

    KernelLoader(const KernelLoader&) = delete;
    KernelLoader& operator=(const KernelLoader&) = delete;

    cl_kernel get(const std::string& name) {
        auto it = kernels_.find(name);
        if (it != kernels_.end()) return it->second;
        cl_int err = CL_SUCCESS;
        cl_kernel k = clCreateKernel(program_, name.c_str(), &err);
        check_cl(err, ("clCreateKernel: " + name).c_str());
        kernels_[name] = k;
        return k;
    }
};

class GPUManager;

//буфер на GPU (RAII, OpenCL-дескриптор скрыт в private)
template <typename T>
class GPUBuffer {
    GPUManager* mgr_ = nullptr;
    cl_mem mem_ = nullptr;
    size_t count_ = 0;
    friend class GPUManager;
public:
    GPUBuffer() = default;
    GPUBuffer(GPUManager* mgr, cl_mem mem, size_t count) : mgr_(mgr), mem_(mem), count_(count) {}
    ~GPUBuffer() { if (mem_) clReleaseMemObject(mem_); }

    GPUBuffer(const GPUBuffer&) = delete;
    GPUBuffer& operator=(const GPUBuffer&) = delete;

    GPUBuffer(GPUBuffer&& other) noexcept : mgr_(other.mgr_), mem_(other.mem_), count_(other.count_) {
        other.mgr_ = nullptr; other.mem_ = nullptr; other.count_ = 0;
    }
    GPUBuffer& operator=(GPUBuffer&& other) noexcept {
        if (this != &other) {
            if (mem_) clReleaseMemObject(mem_);
            mgr_ = other.mgr_; mem_ = other.mem_; count_ = other.count_;
            other.mgr_ = nullptr; other.mem_ = nullptr; other.count_ = 0;
        }
        return *this;
    }

    size_t size() const { return count_; }
    GPUManager& manager() const { return *mgr_; }
    std::vector<T> store() const;
};

// менеджер устройства и очереди OpenCL (RAII)
class GPUManager {
    cl_device_id dev_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    KernelLoader* loader_ = nullptr;
    std::string name_;
    size_t max_wg_ = 0;
    bool fp64_ = false;
public:
    explicit GPUManager(const std::string& vendor = "", int idx = 0) {
        cl_uint np = 0;
        check_cl(clGetPlatformIDs(0, nullptr, &np), "clGetPlatformIDs");
        std::vector<cl_platform_id> plats(np);
        check_cl(clGetPlatformIDs(np, plats.data(), nullptr), "clGetPlatformIDs");

        std::string target = to_lower(vendor);
        std::vector<cl_device_id> devs;
        //сначала ищем gpu, если не найдено то берем любые устройства (ех. cpu)
        cl_device_type types[] = {CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_ALL};
        for (cl_device_type t : types) {
            for (auto p : plats) {
                cl_uint nd = 0;
                if (clGetDeviceIDs(p, t, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
                std::vector<cl_device_id> tmp(nd);
                clGetDeviceIDs(p, t, nd, tmp.data(), nullptr);
                for (auto d : tmp) {
                    std::string v = to_lower(get_dev_str(d, CL_DEVICE_VENDOR));
                    std::string n = to_lower(get_dev_str(d, CL_DEVICE_NAME));
                    if (target.empty() || v.find(target) != std::string::npos || n.find(target) != std::string::npos) {
                        devs.push_back(d);
                    }
                }
            }
            if (!devs.empty()) break;
        }
        if (devs.empty() || idx < 0 || static_cast<size_t>(idx) >= devs.size()) {
            throw std::runtime_error("OpenCL device not found");
        }
        dev_ = devs[idx];
        name_ = get_dev_str(dev_, CL_DEVICE_NAME);
        clGetDeviceInfo(dev_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &max_wg_, nullptr);
        fp64_ = get_dev_str(dev_, CL_DEVICE_EXTENSIONS).find("cl_khr_fp64") != std::string::npos;

        cl_int err = CL_SUCCESS;
        ctx_ = clCreateContext(nullptr, 1, &dev_, nullptr, nullptr, &err);
        check_cl(err, "clCreateContext");
        queue_ = clCreateCommandQueue(ctx_, dev_, 0, &err);
        check_cl(err, "clCreateCommandQueue");
        loader_ = new KernelLoader(ctx_, dev_, KERNEL_SOURCE);
    }

    ~GPUManager() {
        delete loader_;
        if (queue_) clReleaseCommandQueue(queue_);
        if (ctx_) clReleaseContext(ctx_);
    }

    GPUManager(const GPUManager&) = delete;
    GPUManager& operator=(const GPUManager&) = delete;

    void sync() { check_cl(clFinish(queue_), "clFinish"); }
    std::string device_name() const { return name_; }
    size_t max_work_group_size() const { return max_wg_; }
    bool supports_fp64() const { return fp64_; }

    template <typename T>
    GPUBuffer<T> alloc_1d(size_t count) {
        cl_int err = CL_SUCCESS;
        size_t bytes = count > 0 ? count * sizeof(T) : 1;
        cl_mem mem = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        check_cl(err, "clCreateBuffer");
        return GPUBuffer<T>(this, mem, count);
    }

    template <typename T>
    GPUBuffer<T> load_1d(const std::vector<T>& data) {
        auto buf = alloc_1d<T>(data.size());
        if (!data.empty()) {
            check_cl(clEnqueueWriteBuffer(queue_, buf.mem_, CL_TRUE, 0, data.size() * sizeof(T), data.data(), 0, nullptr, nullptr), "write");
        }
        return buf;
    }

    template <typename T>
    void read_1d(const GPUBuffer<T>& buf, std::vector<T>& out) {
        out.resize(buf.count_);
        if (buf.count_ > 0) {
            check_cl(clEnqueueReadBuffer(queue_, buf.mem_, CL_TRUE, 0, buf.count_ * sizeof(T), out.data(), 0, nullptr, nullptr), "read");
        }
    }

    template <typename T>
    void run_binary(const std::string& name, const GPUBuffer<T>& a, const GPUBuffer<T>& b, GPUBuffer<T>& out, size_t block) {
        cl_kernel k = loader_->get(name);
        int n = static_cast<int>(a.count_);
        clSetKernelArg(k, 0, sizeof(cl_mem), &a.mem_);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b.mem_);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out.mem_);
        clSetKernelArg(k, 3, sizeof(int), &n);
        size_t global = round_up(a.count_, block);
        check_cl(clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, &block, 0, nullptr, nullptr), "binary");
    }

    template <typename T>
    void run_unary(const std::string& name, const GPUBuffer<T>& a, GPUBuffer<T>& out, size_t block) {
        cl_kernel k = loader_->get(name);
        int n = static_cast<int>(a.count_);
        clSetKernelArg(k, 0, sizeof(cl_mem), &a.mem_);
        clSetKernelArg(k, 1, sizeof(cl_mem), &out.mem_);
        clSetKernelArg(k, 2, sizeof(int), &n);
        size_t global = round_up(a.count_, block);
        check_cl(clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, &block, 0, nullptr, nullptr), "unary");
    }

    template <typename T>
    void run_reduce(const std::string& name, const GPUBuffer<T>& in, GPUBuffer<T>& out, size_t n, size_t block) {
        cl_kernel k = loader_->get(name);
        int ni = static_cast<int>(n);
        clSetKernelArg(k, 0, sizeof(cl_mem), &in.mem_);
        clSetKernelArg(k, 1, sizeof(cl_mem), &out.mem_);
        clSetKernelArg(k, 2, block * sizeof(T), nullptr);
        clSetKernelArg(k, 3, sizeof(int), &ni);
        size_t global = round_up(n, block);
        check_cl(clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, &block, 0, nullptr, nullptr), "reduce");
    }

    template <typename T>
    void run_matmul(const std::string& name, const GPUBuffer<T>& a, const GPUBuffer<T>& b, GPUBuffer<T>& c, int m, int n, int k, size_t tile) {
        cl_kernel krn = loader_->get(name);
        int ti = static_cast<int>(tile);
        size_t lbytes = tile * tile * sizeof(T);
        clSetKernelArg(krn, 0, sizeof(cl_mem), &a.mem_);
        clSetKernelArg(krn, 1, sizeof(cl_mem), &b.mem_);
        clSetKernelArg(krn, 2, sizeof(cl_mem), &c.mem_);
        clSetKernelArg(krn, 3, lbytes, nullptr);
        clSetKernelArg(krn, 4, lbytes, nullptr);
        clSetKernelArg(krn, 5, sizeof(int), &m);
        clSetKernelArg(krn, 6, sizeof(int), &n);
        clSetKernelArg(krn, 7, sizeof(int), &k);
        clSetKernelArg(krn, 8, sizeof(int), &ti);
        size_t global[2] = {round_up(n, tile), round_up(m, tile)};
        size_t local[2] = {tile, tile};
        check_cl(clEnqueueNDRangeKernel(queue_, krn, 2, nullptr, global, local, 0, nullptr, nullptr), "matmul");
    }
};

template <typename T>
std::vector<T> GPUBuffer<T>::store() const {
    std::vector<T> out;
    mgr_->read_1d(*this, out);
    return out;
}

// обобщенное API без типов OpenCL
template <typename T> struct TypeTag;
template <> struct TypeTag<int32_t> { static constexpr const char* name = "int"; };
template <> struct TypeTag<float>   { static constexpr const char* name = "float"; };
template <> struct TypeTag<double>  { static constexpr const char* name = "double"; };

struct AddOp { static constexpr const char* name = "add"; template <typename T> T operator()(T a, T b) const { return a + b; } };
struct SubOp { static constexpr const char* name = "sub"; template <typename T> T operator()(T a, T b) const { return a - b; } };
struct MulOp { static constexpr const char* name = "mul"; template <typename T> T operator()(T a, T b) const { return a * b; } };
struct DivOp { static constexpr const char* name = "div"; template <typename T> T operator()(T a, T b) const { return a / b; } };
struct SiluOp { static constexpr const char* name = "silu"; template <typename T> T operator()(T x) const { return x / (T(1) + std::exp(-x)); } };
struct GeluOp {
    static constexpr const char* name = "gelu";
    template <typename T> T operator()(T x) const {
        T u = T(0.7978845608) * (x + T(0.044715) * x * x * x);
        return T(0.5) * x * (T(1) + std::tanh(u));
    }
};

template <typename T, typename Op>
GPUBuffer<T> gpu_binary(const GPUBuffer<T>& a, const GPUBuffer<T>& b, Op, size_t block = 256) {
    if (a.size() != b.size()) throw std::invalid_argument("size mismatch");
    auto out = a.manager().template alloc_1d<T>(a.size());
    if (a.size() > 0) a.manager().run_binary(std::string("bin_") + Op::name + "_" + TypeTag<T>::name, a, b, out, block);
    return out;
}

template <typename T, typename Op>
GPUBuffer<T> gpu_unary(const GPUBuffer<T>& a, Op, size_t block = 256) {
    auto out = a.manager().template alloc_1d<T>(a.size());
    if (a.size() > 0) a.manager().run_unary(std::string("un_") + Op::name + "_" + TypeTag<T>::name, a, out, block);
    return out;
}

template <typename T> GPUBuffer<T> gpu_add(const GPUBuffer<T>& a, const GPUBuffer<T>& b, size_t block = 256) { return gpu_binary(a, b, AddOp{}, block); }
template <typename T> GPUBuffer<T> gpu_sub(const GPUBuffer<T>& a, const GPUBuffer<T>& b, size_t block = 256) { return gpu_binary(a, b, SubOp{}, block); }
template <typename T> GPUBuffer<T> gpu_mul(const GPUBuffer<T>& a, const GPUBuffer<T>& b, size_t block = 256) { return gpu_binary(a, b, MulOp{}, block); }
template <typename T> GPUBuffer<T> gpu_div(const GPUBuffer<T>& a, const GPUBuffer<T>& b, size_t block = 256) { return gpu_binary(a, b, DivOp{}, block); }
template <typename T> GPUBuffer<T> gpu_silu(const GPUBuffer<T>& a, size_t block = 256) { return gpu_unary(a, SiluOp{}, block); }
template <typename T> GPUBuffer<T> gpu_gelu(const GPUBuffer<T>& a, size_t block = 256) { return gpu_unary(a, GeluOp{}, block); }

template <typename T>
T gpu_sum(const GPUBuffer<T>& a, size_t block = 256) {
    if (a.size() == 0) return T(0);
    if (block == 0 || (block & (block - 1)) != 0) throw std::invalid_argument("block must be power of 2");
    GPUManager& mgr = a.manager();
    std::string kname = std::string("reduce_sum_") + TypeTag<T>::name;

    size_t cur_n = a.size();
    size_t groups = (cur_n + block - 1) / block;
    auto buf1 = mgr.alloc_1d<T>(groups);
    mgr.run_reduce(kname, a, buf1, cur_n, block);
    if (groups == 1) return buf1.store()[0];

    auto buf2 = mgr.alloc_1d<T>((groups + block - 1) / block);
    GPUBuffer<T>* src = &buf1;
    GPUBuffer<T>* dst = &buf2;
    cur_n = groups;
    while (cur_n > 1) {
        groups = (cur_n + block - 1) / block;
        mgr.run_reduce(kname, *src, *dst, cur_n, block);
        std::swap(src, dst);
        cur_n = groups;
    }
    return src->store()[0];
}

template <typename T>
double gpu_mean(const GPUBuffer<T>& a, size_t block = 256) {
    return a.size() ? static_cast<double>(gpu_sum(a, block)) / a.size() : 0.0;
}

template <typename T>
GPUBuffer<T> gpu_matmul(int m, int n, int k, const GPUBuffer<T>& a, const GPUBuffer<T>& b, size_t tile = 16) {
    if (a.size() != static_cast<size_t>(m) * k || b.size() != static_cast<size_t>(k) * n) {
        throw std::invalid_argument("matrix size mismatch");
    }
    auto c = a.manager().template alloc_1d<T>(static_cast<size_t>(m) * n);
    a.manager().run_matmul(std::string("matmul_tiled_") + TypeTag<T>::name, a, b, c, m, n, k, tile);
    return c;
}

// общие данные и хелперы для тестов и бенчмарков
GPUManager& get_gpu() {
    static GPUManager mgr("", 0);
    return mgr;
}

template <typename T>
std::vector<T> make_data(size_t n, bool no_zeros, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-9, 9);
    std::vector<T> v(n);
    for (size_t i = 0; i < n; i++) {
        int r = dist(rng);
        if (no_zeros && r == 0) r = 1;
        v[i] = std::is_integral<T>::value ? T(r) : T(r) * T(0.37);
    }
    return v;
}

//GoogleTest
template <typename T>
void expect_vec(const std::vector<T>& ref, const std::vector<T>& got) {
    ASSERT_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); i++) {
        if constexpr (std::is_integral<T>::value) ASSERT_EQ(ref[i], got[i]);
        else if constexpr (std::is_same<T, float>::value) ASSERT_NEAR(ref[i], got[i], 1e-3f * (1.0f + std::fabs(ref[i])));
        else ASSERT_NEAR(ref[i], got[i], 1e-6 * (1.0 + std::fabs(ref[i])));
    }
}

template <typename T>
void test_basic() {
    GPUManager& gpu = get_gpu();
    const size_t n = 100003; //не кратно размеру блока
    auto a = make_data<T>(n, false, 1);
    auto b = make_data<T>(n, true, 2);
    auto ga = gpu.load_1d(a);
    auto gb = gpu.load_1d(b);

    auto scalar_bin = [&](auto op) {
        std::vector<T> r(n);
        for (size_t i = 0; i < n; i++) r[i] = op(a[i], b[i]);
        return r;
    };

    expect_vec(scalar_bin(AddOp{}), gpu_add(ga, gb).store());
    expect_vec(scalar_bin(SubOp{}), gpu_sub(ga, gb).store());
    expect_vec(scalar_bin(MulOp{}), gpu_mul(ga, gb).store());
    expect_vec(scalar_bin(DivOp{}), gpu_div(ga, gb).store());

    T ref_sum = 0;
    for (T x : a) ref_sum += x;
    if constexpr (std::is_integral<T>::value) EXPECT_EQ(ref_sum, gpu_sum(ga));
    else EXPECT_NEAR(ref_sum, gpu_sum(ga), 5e-2 + 1e-3 * std::fabs(ref_sum));
    EXPECT_NEAR(static_cast<double>(ref_sum) / n, gpu_mean(ga), 1e-3);

    int m = 37, k = 29, cols = 41;
    auto ma = make_data<T>(m * k, false, 3);
    auto mb = make_data<T>(k * cols, false, 4);
    std::vector<T> ref_c(m * cols, 0);
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++)
            for (int j = 0; j < cols; j++) ref_c[i * cols + j] += ma[i * k + p] * mb[p * cols + j];

    auto gmc = gpu_matmul(m, cols, k, gpu.load_1d(ma), gpu.load_1d(mb), 16);
    expect_vec(ref_c, gmc.store());
}

template <typename T>
void test_act() {
    GPUManager& gpu = get_gpu();
    const size_t n = 100003;
    auto a = make_data<T>(n, false, 5);
    auto ga = gpu.load_1d(a);

    std::vector<T> ref_silu(n), ref_gelu(n);
    for (size_t i = 0; i < n; i++) {
        ref_silu[i] = SiluOp{}(a[i]);
        ref_gelu[i] = GeluOp{}(a[i]);
    }
    expect_vec(ref_silu, gpu_silu(ga).store());
    expect_vec(ref_gelu, gpu_gelu(ga).store());
}

TEST(Gpu, Int32)   { test_basic<int32_t>(); }
TEST(Gpu, Float32) { test_basic<float>(); test_act<float>(); }
TEST(Gpu, Float64) {
    if (!get_gpu().supports_fp64()) GTEST_SKIP() << "no cl_khr_fp64";
    test_basic<double>(); test_act<double>();
}

//Google Benchmark
template <typename T, typename Op>
void BM_Binary(benchmark::State& state) {
    GPUManager& gpu = get_gpu();
    if constexpr (std::is_same<T, double>::value) if (!gpu.supports_fp64()) { state.SkipWithMessage("no fp64"); return; }
    size_t n = state.range(0), bs = state.range(1);
    if (bs > gpu.max_work_group_size()) { state.SkipWithMessage("bs too large"); return; }
    auto ga = gpu.load_1d(make_data<T>(n, false));
    auto gb = gpu.load_1d(make_data<T>(n, true));
    gpu.sync();
    for (auto _ : state) { auto gc = gpu_binary(ga, gb, Op{}, bs); gpu.sync(); benchmark::DoNotOptimize(gc); }
}

template <typename T, typename Op>
void BM_Unary(benchmark::State& state) {
    GPUManager& gpu = get_gpu();
    if constexpr (std::is_same<T, double>::value) if (!gpu.supports_fp64()) { state.SkipWithMessage("no fp64"); return; }
    size_t n = state.range(0), bs = state.range(1);
    if (bs > gpu.max_work_group_size()) { state.SkipWithMessage("bs too large"); return; }
    auto ga = gpu.load_1d(make_data<T>(n, false));
    gpu.sync();
    for (auto _ : state) { auto gc = gpu_unary(ga, Op{}, bs); gpu.sync(); benchmark::DoNotOptimize(gc); }
}

template <typename T>
void BM_Sum(benchmark::State& state) {
    GPUManager& gpu = get_gpu();
    if constexpr (std::is_same<T, double>::value) if (!gpu.supports_fp64()) { state.SkipWithMessage("no fp64"); return; }
    size_t n = state.range(0), bs = state.range(1);
    if (bs > gpu.max_work_group_size()) { state.SkipWithMessage("bs too large"); return; }
    auto ga = gpu.load_1d(make_data<T>(n, false));
    gpu.sync();
    for (auto _ : state) { T s = gpu_sum(ga, bs); benchmark::DoNotOptimize(s); }
}

template <typename T>
void BM_Matmul(benchmark::State& state) {
    GPUManager& gpu = get_gpu();
    if constexpr (std::is_same<T, double>::value) if (!gpu.supports_fp64()) { state.SkipWithMessage("no fp64"); return; }
    int n = state.range(0);
    size_t tile = state.range(1);
    if (tile * tile > gpu.max_work_group_size()) { state.SkipWithMessage("tile too large"); return; }
    auto ga = gpu.load_1d(make_data<T>(n * n, false));
    auto gb = gpu.load_1d(make_data<T>(n * n, false));
    gpu.sync();
    for (auto _ : state) { auto gc = gpu_matmul(n, n, n, ga, gb, tile); gpu.sync(); benchmark::DoNotOptimize(gc); }
}

void args_1d(benchmark::internal::Benchmark* b) { b->ArgsProduct({{1000, 100000, 10000000}, {64, 128, 256}})->Unit(benchmark::kMillisecond); }
void args_mm(benchmark::internal::Benchmark* b) { b->ArgsProduct({{64, 256, 512}, {8, 16}})->Unit(benchmark::kMillisecond); }

BENCHMARK(BM_Binary<int32_t, AddOp>)->Apply(args_1d);
BENCHMARK(BM_Binary<int32_t, DivOp>)->Apply(args_1d);
BENCHMARK(BM_Sum<int32_t>)->Apply(args_1d);
BENCHMARK(BM_Matmul<int32_t>)->Apply(args_mm);

BENCHMARK(BM_Binary<float, AddOp>)->Apply(args_1d);
BENCHMARK(BM_Binary<float, DivOp>)->Apply(args_1d);
BENCHMARK(BM_Sum<float>)->Apply(args_1d);
BENCHMARK(BM_Unary<float, SiluOp>)->Apply(args_1d);
BENCHMARK(BM_Unary<float, GeluOp>)->Apply(args_1d);
BENCHMARK(BM_Matmul<float>)->Apply(args_mm);

BENCHMARK(BM_Binary<double, AddOp>)->Apply(args_1d);
BENCHMARK(BM_Binary<double, DivOp>)->Apply(args_1d);
BENCHMARK(BM_Sum<double>)->Apply(args_1d);
BENCHMARK(BM_Unary<double, SiluOp>)->Apply(args_1d);
BENCHMARK(BM_Unary<double, GeluOp>)->Apply(args_1d);
BENCHMARK(BM_Matmul<double>)->Apply(args_mm);

int main(int argc, char** argv) {
    printf("OpenCL device: %s\n", get_gpu().device_name().c_str());
    testing::InitGoogleTest(&argc, argv);
    int test_res = RUN_ALL_TESTS();
    if (test_res != 0) return test_res;

    benchmark::AddCustomContext("OpenCL Device", get_gpu().device_name());
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}