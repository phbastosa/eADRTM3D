# ifndef MODELING_CUH
# define MODELING_CUH

# include <cuda_runtime.h>

# include "../geometry/geometry.hpp"

# define DGS 8

# define NSWEEPS 8
# define MESHDIM 3

# define NTHREADS 256

class Modeling
{
private:

    bool snapshot;
    int snapCount;
    
    std::vector<int> snapId;
    
    float * snapshot_in = nullptr;
    float * snapshot_out = nullptr;

    float * h_seism_Ps = nullptr;
    float * h_seism_Vx = nullptr;
    float * h_seism_Vy = nullptr;
    float * h_seism_Vz = nullptr;

    float * d_seism_Ps = nullptr;
    float * d_seism_Vx = nullptr;
    float * d_seism_Vy = nullptr;
    float * d_seism_Vz = nullptr;

    void set_models();
    void set_wavelet();
    void set_dampers();
    void set_eikonal();

    void set_geometry();
    void set_snapshots();
    void set_seismogram();
    void set_wavefields();

    void source_injection();
    void time_propagation();
    void wavefield_refresh();
    void get_shot_position();

    void compute_eikonal();
    void compute_snapshots();
    void compute_seismogram();
    void export_seismograms();

    void show_information();
    void show_time_progress();

    void expand_boundary(float * input, float * output);
    void reduce_boundary(float * input, float * output);
    
    int iDivUp(int a, int b);

protected:

    float dx, dy, dz, dt;
    int nxx, nyy, nzz, volsize;
    int nt, nx, ny, nz, nb, nPoints;
    int srcId, recId, sIdx, sIdy, sIdz;
    int tlag, nsnap, isnap, fsnap, timeId;

    float bd, fmax;

    int total_levels;    
    float sx, sy, sz;    
    float dz2i, dx2i, dy2i, dsum;
    float dz2dx2, dz2dy2, dx2dy2;

    bool eikonalClip; 
    bool compression;

    int * d_sgnv = nullptr;
    int * d_sgnt = nullptr;

    float * d_skw = nullptr;
    float * d_rkwPs = nullptr;
    float * d_rkwVx = nullptr;
    float * d_rkwVy = nullptr;
    float * d_rkwVz = nullptr;

    int * d_rIdx = nullptr;
    int * d_rIdy = nullptr;
    int * d_rIdz = nullptr;

    float * d_wavelet = nullptr;

    Geometry * geometry;

    std::string snapshot_folder;
    std::string seismogram_folder;

    std::string modeling_type;
    std::string modeling_name;

    float * d1D = nullptr;
    float * d2D = nullptr;
    float * d3D = nullptr;

    float * d_S = nullptr;     
    float * d_T = nullptr;

    float * d_B = nullptr;     
    float * d_L = nullptr; 
    float * d_M = nullptr; 

    float * d_Ps = nullptr;
    float * d_Vx = nullptr;
    float * d_Vy = nullptr;
    float * d_Vz = nullptr;

    float * d_Txx = nullptr;
    float * d_Tyy = nullptr;
    float * d_Tzz = nullptr;

    float * d_Txz = nullptr;
    float * d_Tyz = nullptr;
    float * d_Txy = nullptr;

    void set_src_weights();
    void set_rec_weights();

    void compute_velocity();
    void compute_pressure();

public:

    std::string parameters;

    void set_parameters();
    void run_wave_propagation();
};

__global__ void time_set(float * T, int volsize);

__global__ void time_init(float * T, float * S, float sx, float sy, float sz, float dx, float dy, 
                          float dz, int sIdx, int sIdy, int sIdz, int nxx, int nyy, int nzz, int nb);

__global__ void inner_sweep(float * S, float * T, int * sgnt, int * sgnv, int sgni, int sgnj, int sgnk, 
                            int level, int xOffset, int yOffset, int xSweepOffset, int ySweepOffset, int zSweepOffset, 
                            int nxx, int nyy, int nzz, float dx, float dy, float dz, float dx2i, float dy2i, float dz2i, 
                            float dz2dx2, float dz2dy2, float dx2dy2, float dsum);

__global__ void apply_source(float * Txx, float * Tyy, float * Tzz, float * skw, float * wavelet, int sIdx, int sIdy, 
                             int sIdz, int tId, int nxx, int nzz, float dx, float dy, float dz);

__global__ void solve_8E2T_velocity(float * Vx, float * Vy, float * Vz, float * Txx, float * Tyy, float * Tzz, float * Txz, 
                                    float * Tyz, float * Txy, float * T, float * B, float * damp1D, float * damp2D, float * damp3D, 
                                    float dx, float dy, float dz, float dt, int tId, int tlag, int nxx, int nyy, int nzz, int nb);

__global__ void solve_8E2T_pressure(float * Vx, float * Vy, float * Vz, float * Txx, float * Tyy, float * Tzz, float * Txz, 
                                    float * Tyz, float * Txy, float * P, float * T, float * M, float * L, int tId, int tlag, 
                                    float dx, float dy, float dz, float dt, int nxx, int nyy, int nzz);

__global__ void get_seismogram_GPU(float * Ps, float * Vx, float * Vy, float * Vz, int * rIdx, int * rIdy, int * rIdz, float * rkwPs, 
                                   float * rkwVx, float * rkwVy, float * rkwVz, float * seism_Ps, float * seism_Vx, float * seism_Vy, 
                                   float * seism_Vz, int nrec, int tId, int tlag, int nt, int nxx, int nzz);

__device__ float get_boundary_damper(float * damp1D, float * damp2D, float * damp3D, int i, int j, int k, int nxx, int nyy, int nzz, int nabc);

# endif