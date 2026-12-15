# include "modeling.cuh"

void Modeling::set_parameters()
{
    nx = std::stoi(catch_parameter("x_samples", parameters));
    ny = std::stoi(catch_parameter("y_samples", parameters));
    nz = std::stoi(catch_parameter("z_samples", parameters));

    dx = std::stof(catch_parameter("x_spacing", parameters));
    dy = std::stof(catch_parameter("y_spacing", parameters));
    dz = std::stof(catch_parameter("z_spacing", parameters));

    nt = std::stoi(catch_parameter("time_samples", parameters));
    dt = std::stof(catch_parameter("time_spacing", parameters));
    
    fmax = std::stof(catch_parameter("max_frequency", parameters));

    nb = std::stoi(catch_parameter("boundary_samples", parameters));
    bd = std::stof(catch_parameter("boundary_damping", parameters));
    
    isnap = std::stoi(catch_parameter("beg_snap", parameters));
    fsnap = std::stoi(catch_parameter("end_snap", parameters));
    nsnap = std::stoi(catch_parameter("num_snap", parameters));

    snapshot = str2bool(catch_parameter("snapshot", parameters));

    snapshot_folder = catch_parameter("snapshot_folder", parameters);
    seismogram_folder = catch_parameter("seismogram_folder", parameters);

    nPoints = nx*ny*nz;

    nxx = nx + 2*nb;
    nyy = ny + 2*nb;
    nzz = nz + 2*nb;

    volsize = nxx*nyy*nzz;

    set_models();
    set_wavelet();
    set_dampers();
    set_eikonal();
    set_geometry();
    set_snapshots();
    set_seismogram();
    set_wavefields();
}

void Modeling::set_models()
{
    std::string vp_file = catch_parameter("vp_file", parameters);
    std::string vs_file = catch_parameter("vs_file", parameters);
    std::string ro_file = catch_parameter("ro_file", parameters);

    auto * vp = new float[nPoints]();
    auto * vs = new float[nPoints]();
    auto * ro = new float[nPoints]();
    
    import_binary_float(vp_file, vp, nPoints);
    import_binary_float(vs_file, vs, nPoints);
    import_binary_float(ro_file, ro, nPoints);

    auto * Vp = new float[volsize]();
    auto * Vs = new float[volsize]();
    auto * Ro = new float[volsize]();
    
    expand_boundary(vp, Vp);
    expand_boundary(vs, Vs);
    expand_boundary(ro, Ro);

    float * h_S = new float[volsize]();
    float * h_B = new float[volsize]();
    float * h_L = new float[volsize]();
    float * h_M = new float[volsize]();

    for (int index = 0; index < volsize; index++)
    {
        h_S[index] = 1.0f / Vp[index];
        h_B[index] = 1.0f / Ro[index];

        h_M[index] = Ro[index]*Vs[index]*Vs[index];
        h_L[index] = Ro[index]*Vp[index]*Vp[index] - 2.0f*h_M[index];
    }

    cudaMalloc((void**)&(d_S), volsize*sizeof(float));
    cudaMalloc((void**)&(d_B), volsize*sizeof(float));
    cudaMalloc((void**)&(d_L), volsize*sizeof(float));
    cudaMalloc((void**)&(d_M), volsize*sizeof(float));
    
    cudaMemcpy(d_S, h_S, volsize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, volsize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_L, h_L, volsize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, volsize*sizeof(float), cudaMemcpyHostToDevice);

    delete[] vp; delete[] vs; delete[] ro; 
    delete[] Vp; delete[] Vs; delete[] Ro;
    
    delete[] h_S; delete[] h_B; 
    delete[] h_L; delete[] h_M;
}

void Modeling::expand_boundary(float * input, float * output)
{
    for (int index = 0; index < nPoints; index++)
    {
        int k = (int) (index / (nx*nz));         
        int j = (int) (index - k*nx*nz) / nz;    
        int i = (int) (index - j*nz - k*nx*nz);  

        output[(i + nb) + (j + nb)*nzz + (k + nb)*nxx*nzz] = input[i + j*nz + k*nx*nz];       
    }

    for (int k = nb; k < nyy - nb; k++)
    {   
        for (int j = nb; j < nxx - nb; j++)
        {
            for (int i = 0; i < nb; i++)            
            {
                output[i + j*nzz + k*nxx*nzz] = input[0 + (j - nb)*nz + (k - nb)*nx*nz];
                output[(nzz - i - 1) + j*nzz + k*nxx*nzz] = input[(nz - 1) + (j - nb)*nz + (k - nb)*nx*nz];
            }
        }
    }

    for (int k = 0; k < nyy; k++)
    {   
        for (int j = 0; j < nb; j++)
        {
            for (int i = 0; i < nzz; i++)
            {
                output[i + j*nzz + k*nxx*nzz] = output[i + nb*nzz + k*nxx*nzz];
                output[i + (nxx - j - 1)*nzz + k*nxx*nzz] = output[i + (nxx - nb - 1)*nzz + k*nxx*nzz];
            }
        }
    }

    for (int k = 0; k < nb; k++)
    {   
        for (int j = 0; j < nxx; j++)
        {
            for (int i = 0; i < nzz; i++)
            {
                output[i + j*nzz + k*nxx*nzz] = output[i + j*nzz + nb*nxx*nzz];
                output[i + j*nzz + (nyy - k - 1)*nxx*nzz] = output[i + j*nzz + (nyy - nb - 1)*nxx*nzz];
            }
        }
    }
}

void Modeling::reduce_boundary(float * input, float * output)
{
    for (int index = 0; index < nPoints; index++)
    {
        int k = (int) (index / (nx*nz));         
        int j = (int) (index - k*nx*nz) / nz;    
        int i = (int) (index - j*nz - k*nx*nz);  

        output[i + j*nz + k*nx*nz] = input[(i + nb) + (j + nb)*nzz + (k + nb)*nxx*nzz];
    }
}

void Modeling::set_wavelet()
{
    float * signal_aux1 = new float[nt]();
    float * signal_aux2 = new float[nt]();

    float t0 = 2.0f*sqrtf(M_PI) / fmax;
    float fc = fmax / (3.0f * sqrtf(M_PI));

    tlag = (int)((t0 + 0.5f*dt) / dt);

    for (int n = 0; n < nt; n++)
    {
        float td = n*dt - t0;

        float arg = M_PI*M_PI*M_PI*fc*fc*td*td;

        signal_aux1[n] = 1e5f*(1.0f - 2.0f*arg)*expf(-arg);
    }

    for (int n = 0; n < nt; n++)
    {
        float summation = 0;
        for (int i = 0; i < n; i++)
            summation += signal_aux1[i];    
        
        signal_aux2[n] = summation;
    }

    cudaMalloc((void**)&(d_wavelet), nt*sizeof(float));

    cudaMemcpy(d_wavelet, signal_aux2, nt*sizeof(float), cudaMemcpyHostToDevice);

    delete[] signal_aux1;
    delete[] signal_aux2;    
}

void Modeling::set_dampers()
{
    float * damp1D = new float[nb]();
    float * damp2D = new float[nb*nb]();
    float * damp3D = new float[nb*nb*nb]();

    for (int i = 0; i < nb; i++) 
    {
        damp1D[i] = expf(-powf(bd * (nb - i), 2.0f));
    }

    for(int i = 0; i < nb; i++) 
    {
        for (int j = 0; j < nb; j++)
        {   
            damp2D[j + i*nb] += damp1D[i];
            damp2D[i + j*nb] += damp1D[i];
        }
    }

    for (int i  = 0; i < nb; i++)
    {
        for(int j = 0; j < nb; j++)
        {
            for(int k = 0; k < nb; k++)
            {
                damp3D[i + j*nb + k*nb*nb] += damp2D[i + j*nb];
                damp3D[i + j*nb + k*nb*nb] += damp2D[j + k*nb];
                damp3D[i + j*nb + k*nb*nb] += damp2D[i + k*nb];
            }
        }
    }    

    for (int index = 0; index < nb*nb; index++)
        damp2D[index] -= 1.0f;

    for (int index = 0; index < nb*nb*nb; index++)
        damp3D[index] -= 5.0f;    

	cudaMalloc((void**)&(d1D), nb*sizeof(float));
	cudaMalloc((void**)&(d2D), nb*nb*sizeof(float));
	cudaMalloc((void**)&(d3D), nb*nb*nb*sizeof(float));

	cudaMemcpy(d1D, damp1D, nb*sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d2D, damp2D, nb*nb*sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d3D, damp3D, nb*nb*nb*sizeof(float), cudaMemcpyHostToDevice);

    delete[] damp1D;
    delete[] damp2D;
    delete[] damp3D;
}

void Modeling::set_eikonal()
{
    dz2i = 1.0f / (dz*dz);
    dx2i = 1.0f / (dx*dx);
    dy2i = 1.0f / (dy*dy);

    dz2dx2 = dz2i * dx2i;
    dz2dy2 = dz2i * dy2i;
    dx2dy2 = dx2i * dy2i;

    dsum = dz2i + dx2i + dy2i;

    total_levels = (nxx - 1) + (nyy - 1) + (nzz - 1);

    std::vector<std::vector<int>> sgnv = {{1,1,1}, {0,1,1}, {1,1,0}, {0,1,0}, {1,0,1}, {0,0,1}, {1,0,0}, {0,0,0}};
    std::vector<std::vector<int>> sgnt = {{1,1,1}, {-1,1,1}, {1,1,-1}, {-1,1,-1}, {1,-1,1}, {-1,-1,1}, {1,-1,-1}, {-1,-1,-1}};

    int * h_sgnv = new int[NSWEEPS*MESHDIM]();
    int * h_sgnt = new int[NSWEEPS*MESHDIM](); 

    for (int index = 0; index < NSWEEPS*MESHDIM; index++)
    {
        int j = index / NSWEEPS;
        int i = index % NSWEEPS;				

	    h_sgnv[i + j * NSWEEPS] = sgnv[i][j];
	    h_sgnt[i + j * NSWEEPS] = sgnt[i][j];
    }

    cudaMalloc((void**)&(d_T), volsize*sizeof(float));

    cudaMalloc((void**)&(d_sgnv), NSWEEPS*MESHDIM*sizeof(int));
    cudaMalloc((void**)&(d_sgnt), NSWEEPS*MESHDIM*sizeof(int));

    cudaMemcpy(d_sgnv, h_sgnv, NSWEEPS*MESHDIM*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sgnt, h_sgnt, NSWEEPS*MESHDIM*sizeof(int), cudaMemcpyHostToDevice);

    std::vector<std::vector<int>>().swap(sgnv);
    std::vector<std::vector<int>>().swap(sgnt);

    delete[] h_sgnt;
    delete[] h_sgnv;
}

void Modeling::set_geometry()
{
    geometry = new Geometry();
    geometry->parameters = parameters;
    geometry->set_parameters();

    cudaMalloc((void**)&(d_skw), DGS*DGS*DGS*sizeof(float));

    cudaMalloc((void**)&(d_rIdx), geometry->nrec*sizeof(int));
    cudaMalloc((void**)&(d_rIdy), geometry->nrec*sizeof(int));
    cudaMalloc((void**)&(d_rIdz), geometry->nrec*sizeof(int));
    
    cudaMalloc((void**)&(d_rkwPs), DGS*DGS*DGS*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_rkwVx), DGS*DGS*DGS*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_rkwVy), DGS*DGS*DGS*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_rkwVz), DGS*DGS*DGS*geometry->nrec*sizeof(float));

    set_rec_weights();
}

void Modeling::set_rec_weights()
{
    int * h_rIdx = new int[geometry->nrec]();
    int * h_rIdy = new int[geometry->nrec]();
    int * h_rIdz = new int[geometry->nrec]();

    float * h_rkwPs = new float[DGS*DGS*DGS*geometry->nrec]();
    float * h_rkwVx = new float[DGS*DGS*DGS*geometry->nrec]();
    float * h_rkwVy = new float[DGS*DGS*DGS*geometry->nrec]();
    float * h_rkwVz = new float[DGS*DGS*DGS*geometry->nrec]();

    for (recId = 0; recId < geometry->nrec; recId++)
    {
        float rx = geometry->xrec[recId];
        float ry = geometry->yrec[recId];
        float rz = geometry->zrec[recId];
        
        int rIdx = (int)(rx / dx);
        int rIdy = (int)(ry / dy);
        int rIdz = (int)(rz / dz);
    
        auto rkwPs = kaiser_weights(rx, ry, rz, rIdx, rIdy, rIdz, dx, dy, dz);
        auto rkwVx = kaiser_weights(rx + 0.5f*dx, ry, rz, rIdx, rIdy, rIdz, dx, dy, dz);
        auto rkwVy = kaiser_weights(rx, ry + 0.5f*dy, rz, rIdx, rIdy, rIdz, dx, dy, dz);
        auto rkwVz = kaiser_weights(rx, ry, rz + 0.5f*dz, rIdx, rIdy, rIdz, dx, dy, dz);
        
        for (int zId = 0; zId < DGS; zId++)
        {
            for (int xId = 0; xId < DGS; xId++)
            {
                for (int yId = 0; yId < DGS; yId++)
                {
                    h_rkwPs[zId + xId*DGS + yId*DGS*DGS + recId*DGS*DGS*DGS] = rkwPs[zId][xId][yId];
                    h_rkwVx[zId + xId*DGS + yId*DGS*DGS + recId*DGS*DGS*DGS] = rkwVx[zId][xId][yId];
                    h_rkwVy[zId + xId*DGS + yId*DGS*DGS + recId*DGS*DGS*DGS] = rkwVy[zId][xId][yId];
                    h_rkwVz[zId + xId*DGS + yId*DGS*DGS + recId*DGS*DGS*DGS] = rkwVz[zId][xId][yId];
                }
            }
        }

        h_rIdx[recId] = rIdx + nb;
        h_rIdy[recId] = rIdy + nb;
        h_rIdz[recId] = rIdz + nb;
    }

    cudaMemcpy(d_rkwPs, h_rkwPs, DGS*DGS*DGS*geometry->nrec*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rkwVx, h_rkwVx, DGS*DGS*DGS*geometry->nrec*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rkwVy, h_rkwVy, DGS*DGS*DGS*geometry->nrec*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rkwVz, h_rkwVz, DGS*DGS*DGS*geometry->nrec*sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(d_rIdx, h_rIdx, geometry->nrec*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rIdy, h_rIdy, geometry->nrec*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rIdz, h_rIdz, geometry->nrec*sizeof(int), cudaMemcpyHostToDevice);

    delete[] h_rkwPs;
    delete[] h_rkwVx;
    delete[] h_rkwVy;
    delete[] h_rkwVz;

    delete[] h_rIdx;
    delete[] h_rIdy;
    delete[] h_rIdz;
}

void Modeling::set_snapshots()
{
    if (snapshot)
    {
        if (nsnap == 1) 
            snapId.push_back(isnap);
        else 
        {
            for (int i = 0; i < nsnap; i++) 
                snapId.push_back(isnap + i * (fsnap - isnap) / (nsnap - 1));
        }
        
        snapshot_in = new float[volsize]();
        snapshot_out = new float[nPoints]();
    }
}

void Modeling::set_seismogram()
{
    h_seism_Ps = new float[nt*geometry->nrec]();
    h_seism_Vx = new float[nt*geometry->nrec]();
    h_seism_Vy = new float[nt*geometry->nrec]();
    h_seism_Vz = new float[nt*geometry->nrec]();

    cudaMalloc((void**)&(d_seism_Ps), nt*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_seism_Vx), nt*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_seism_Vy), nt*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_seism_Vz), nt*geometry->nrec*sizeof(float));
}

void Modeling::set_wavefields()
{
    cudaMalloc((void**)&(d_T), volsize*sizeof(float));

    cudaMalloc((void**)&(d_Ps), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Vx), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Vy), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Vz), volsize*sizeof(float));

    cudaMalloc((void**)&(d_Txx), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Tyy), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Tzz), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Txz), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Tyz), volsize*sizeof(float));
    cudaMalloc((void**)&(d_Txy), volsize*sizeof(float));
}

void Modeling::run_wave_propagation()
{
    for (srcId = 0; srcId < geometry->nsrc; srcId++)
    {
        get_shot_position();
        show_information();
        time_propagation();
        export_seismograms();
    }
}

void Modeling::get_shot_position()
{
    sx = geometry->xsrc[srcId];
    sy = geometry->ysrc[srcId];
    sz = geometry->zsrc[srcId];

    sIdx = (int)(sx / dx);
    sIdy = (int)(sy / dy);
    sIdz = (int)(sz / dz);

    set_src_weights();

    sIdx += nb;
    sIdy += nb;
    sIdz += nb;
}

void Modeling::set_src_weights()
{
    float * h_skw = new float[DGS*DGS*DGS]();

    auto skw = kaiser_weights(sx, sy, sz, sIdx, sIdy, sIdz, dx, dy, dz);

    for (int yId = 0; yId < DGS; yId++)
        for (int xId = 0; xId < DGS; xId++)
            for (int zId = 0; zId < DGS; zId++)
                h_skw[zId + xId*DGS + yId*DGS*DGS] = skw[zId][xId][yId];

    cudaMemcpy(d_skw, h_skw, DGS*DGS*DGS*sizeof(float), cudaMemcpyHostToDevice);
    
    delete[] h_skw;
}

void Modeling::show_information()
{
    auto clear = system("clear");
    
    std::cout << "-----------------------------------------------------------\n";
    std::cout << " \033[34meADRTM3D\033[0;0m -------------------------------------------\n";
    std::cout << "-----------------------------------------------------------\n\n";

    std::cout << "Model dimensions: (z = " << (nz - 1)*dz << 
                                  ", x = " << (nx - 1)*dx <<
                                  ", y = " << (ny - 1)*dy << ") m\n\n";

    std::cout << "Running shot " << srcId + 1 << " of " << geometry->nsrc << " in total\n\n";

    std::cout << "Current shot position: (z = " << sz << ", x = " << sx << ", y = " << sy << ") m\n\n";

    std::cout << "Elastic Isotropic Modeling with SSG-FD Method\n";
}

void Modeling::time_propagation()
{
    compute_eikonal();
    wavefield_refresh();

    if (snapshot)
    {
        snapCount = 0;

        cudaMemcpy(snapshot_in, d_T, volsize*sizeof(float), cudaMemcpyDeviceToHost);
        reduce_boundary(snapshot_in, snapshot_out);
        export_binary_float(snapshot_folder + "eikonal_" + std::to_string(nz) + "x" + std::to_string(nx) + "x" + std::to_string(ny) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    
    }

    for (timeId = 0; timeId < nt + tlag; timeId++)
    {
        source_injection();
        compute_velocity();
        compute_pressure();
        compute_snapshots();
        compute_seismogram();    
        show_time_progress();
    }
}

void Modeling::compute_eikonal()
{
    dim3 blk_set(NTHREADS);
    dim3 grd_set((volsize + blk_set.x - 1) / blk_set.x);

    time_set<<<grd_set,blk_set>>>(d_T, volsize);

    dim3 grd_init(1,1,1);
    dim3 blk_init(MESHDIM,MESHDIM,MESHDIM);

    time_init<<<grd_init,blk_init>>>(d_T,d_S,sx,sy,sz,dx,dy,dz,sIdx,sIdy,sIdz,nxx,nyy,nzz,nb);

    for (int sweep = 0; sweep < NSWEEPS; sweep++)
    { 
	    int start = (sweep == 3 || sweep == 5 || sweep == 6 || sweep == 7) ? total_levels : MESHDIM;
	    int end = (start == MESHDIM) ? total_levels + 1 : MESHDIM - 1;
	    int incr = (start == MESHDIM) ? true : false;

	    int xSweepOff = (sweep == 3 || sweep == 4) ? nxx : 0;
	    int ySweepOff = (sweep == 2 || sweep == 5) ? nyy : 0;
	    int zSweepOff = (sweep == 1 || sweep == 6) ? nzz : 0;
		
	    for (int level = start; level != end; level = (incr) ? level + 1 : level - 1)
	    {			
            int xs = max(1, level - (nyy + nzz));	
            int ys = max(1, level - (nxx + nzz));
            
            int xe = min(nxx, level - (MESHDIM - 1));
            int ye = min(nyy, level - (MESHDIM - 1));	
            
            int xr = xe - xs + 1;
            int yr = ye - ys + 1;

            int nThreads = xr * yr;
                
            dim3 bs(16, 16, 1);

            if (nThreads < 32) { bs.x = xr; bs.y = yr; }  

            dim3 gs(iDivUp(xr, bs.x), iDivUp(yr , bs.y), 1);
                
            int sgni = sweep + 0*NSWEEPS;
            int sgnj = sweep + 1*NSWEEPS;
            int sgnk = sweep + 2*NSWEEPS;

            inner_sweep<<<gs, bs>>>(d_S, d_T, d_sgnt, d_sgnv, sgni, sgnj, sgnk, level, xs, ys, 
                                    xSweepOff, ySweepOff, zSweepOff, nxx, nyy, nzz, dx, dy, dz, 
                                    dx2i, dy2i, dz2i, dz2dx2, dz2dy2, dx2dy2, dsum);
	    }
    }
}

void Modeling::wavefield_refresh()
{
    cudaMemset(d_Ps, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Vx, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Vy, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Vz, 0.0f, volsize*sizeof(float));
    
    cudaMemset(d_Txx, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Tyy, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Tzz, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Txz, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Tyz, 0.0f, volsize*sizeof(float));
    cudaMemset(d_Txy, 0.0f, volsize*sizeof(float));

    cudaMemset(d_seism_Ps, 0.0f, nt*geometry->nrec*sizeof(float));
    cudaMemset(d_seism_Vx, 0.0f, nt*geometry->nrec*sizeof(float));
    cudaMemset(d_seism_Vz, 0.0f, nt*geometry->nrec*sizeof(float));
}

void Modeling::source_injection()
{
    dim3 block(1,1,1);
    dim3 grid(DGS,DGS,DGS);

    if (timeId < nt) 
        apply_source<<<grid,block>>>(d_Txx, d_Tyy, d_Tzz, d_skw, d_wavelet, sIdx, sIdy, sIdz, timeId, nxx, nzz, dx, dy, dz);     
}

void Modeling::compute_velocity()
{
    dim3 blk(NTHREADS);
    dim3 grd((volsize + blk.x - 1) / blk.x);

    solve_8E2T_velocity<<<grd,blk>>>(d_Vx,d_Vy,d_Vz,d_Txx,d_Tyy,d_Tzz,d_Txz,d_Tyz,d_Txy,d_T,
                                     d_B,d1D,d2D,d3D,dx,dy,dz,dt,timeId,tlag,nxx,nyy,nzz,nb);
}

void Modeling::compute_pressure()
{
    dim3 blk(NTHREADS);
    dim3 grd((volsize + blk.x - 1) / blk.x);

    solve_8E2T_pressure<<<grd,blk>>>(d_Vx,d_Vy,d_Vz,d_Txx,d_Tyy,d_Tzz,d_Txz,d_Tyz,d_Txy,
                                     d_Ps,d_T,d_M,d_L,timeId,tlag,dx,dy,dz,dt,nxx,nyy,nzz);
}

void Modeling::compute_snapshots()
{
    if (snapshot)
    {
        if (snapCount < snapId.size())
        {
            if ((timeId-tlag) == snapId[snapCount])
            {
                std::string suffix = std::to_string(timeId-tlag) + "_" + 
                                     std::to_string(nz) + "x" + 
                                     std::to_string(nx) + "x" + 
                                     std::to_string(ny) + "_shot_" + 
                                     std::to_string(srcId+1) + ".bin";

                cudaMemcpy(snapshot_in, d_Ps, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Ps_step" + suffix, snapshot_out, nPoints);    
       
                cudaMemcpy(snapshot_in, d_Vx, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Vx_step" + suffix, snapshot_out, nPoints);    
                
                cudaMemcpy(snapshot_in, d_Vy, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Vy_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Vz, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Vz_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Txx, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Txx_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Tyy, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Tyy_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Tzz, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Tzz_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Txy, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Txy_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Tyz, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Tyz_step" + suffix, snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Txz, volsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Txz_step" + suffix, snapshot_out, nPoints);    

                ++snapCount;
            }
        }
    }
}

void Modeling::compute_seismogram()
{    
    dim3 blk(NTHREADS);
    dim3 grd((geometry->nrec + blk.x + 1) / blk.x);

    get_seismogram_GPU<<<grd,blk>>>(d_Ps, d_Vx, d_Vy, d_Vz, d_rIdx, d_rIdy, d_rIdz, 
                                    d_rkwPs, d_rkwVx, d_rkwVy, d_rkwVz, d_seism_Ps, 
                                    d_seism_Vx, d_seism_Vy, d_seism_Vz, geometry->nrec, 
                                    timeId, tlag, nt, nxx, nzz);     
}

void Modeling::show_time_progress()
{
    if (timeId > tlag)
    {
        if ((timeId - tlag) % (int)(nt / 10) == 0) 
        {
            show_information();
            
            int percent = (int)floorf((float)(timeId - tlag + 1) / (float)(nt) * 100.0f);  
            
            std::cout << "\nPropagation progress: " << percent << " % \n";
        }   
    }
}

void Modeling::export_seismograms()
{   
    cudaMemcpy(h_seism_Ps, d_seism_Ps, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    
    cudaMemcpy(h_seism_Vx, d_seism_Vx, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    
    cudaMemcpy(h_seism_Vy, d_seism_Vy, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    
    cudaMemcpy(h_seism_Vz, d_seism_Vz, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    

    std::string seismPs = seismogram_folder + "seismogram_Ps_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";
    std::string seismVx = seismogram_folder + "seismogram_Vx_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";
    std::string seismVy = seismogram_folder + "seismogram_Vy_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";
    std::string seismVz = seismogram_folder + "seismogram_Vz_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";

    export_binary_float(seismPs, h_seism_Ps, nt*geometry->nrec);    
    export_binary_float(seismVx, h_seism_Vx, nt*geometry->nrec);    
    export_binary_float(seismVy, h_seism_Vy, nt*geometry->nrec);    
    export_binary_float(seismVz, h_seism_Vz, nt*geometry->nrec);    
}

int Modeling::iDivUp(int a, int b) 
{ 
    return ( (a % b) != 0 ) ? (a / b + 1) : (a / b); 
}

__global__ void time_set(float * T, int volsize)
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index < volsize) T[index] = 1e6f;
}

__global__ void time_init(float * T, float * S, float sx, float sy, float sz, float dx, float dy, 
                          float dz, int sIdx, int sIdy, int sIdz, int nxx, int nyy, int nzz, int nb)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    int k = threadIdx.z + blockIdx.z * blockDim.z;

    int zi = sIdz + (i - 1);
    int xi = sIdx + (j - 1);
    int yi = sIdy + (k - 1);

    int index = zi + xi * nzz + yi * nxx * nzz;

    float rx = (xi - nb) * dx - sx;
    float ry = (yi - nb) * dy - sy;
    float rz = (zi - nb) * dz - sz;

    T[index] = S[index] * sqrtf(rx*rx + ry*ry + rz*rz);
}

__global__ void inner_sweep(float * S, float * T, int * sgnt, int * sgnv, int sgni, int sgnj, int sgnk, 
                            int level, int xOffset, int yOffset, int xSweepOffset, int ySweepOffset, int zSweepOffset, 
                            int nxx, int nyy, int nzz, float dx, float dy, float dz, float dx2i, float dy2i, float dz2i, 
                            float dz2dx2, float dz2dy2, float dx2dy2, float dsum)
{
    int x = (blockIdx.x * blockDim.x + threadIdx.x) + xOffset;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) + yOffset;

    float ta, tb, tc, t1, t2, t3, Sref;
    float t1D1, t1D2, t1D3, t1D, t2D1, t2D2, t2D3, t2D, t3D;

    if ((x < nxx) && (y < nyy)) 
    {
	    int z = level - (x + y);
		
        if ((z >= 0) && (z < nzz))	
        {
            int i = abs(z - zSweepOffset);
            int j = abs(x - xSweepOffset);
            int k = abs(y - ySweepOffset);

            if ((i > 0) && (i < nzz-1) && (j > 0) && (j < nxx-1) && (k > 0) && (k < nyy-1))
            {		
                int i1 = i - sgnv[sgni];
                int j1 = j - sgnv[sgnj];
                int k1 = k - sgnv[sgnk];

                int ijk = i + j*nzz + k*nxx*nzz;
                        
                float tv = T[(i - sgnt[sgni]) + j*nzz + k*nxx*nzz];
                float te = T[i + (j - sgnt[sgnj])*nzz + k*nxx*nzz];
                float tn = T[i + j*nzz + (k - sgnt[sgnk])*nxx*nzz];

                float tev = T[(i - sgnt[sgni]) + (j - sgnt[sgnj])*nzz + k*nxx*nzz];
                float ten = T[i + (j - sgnt[sgnj])*nzz + (k - sgnt[sgnk])*nxx*nzz];
                float tnv = T[(i - sgnt[sgni]) + j*nzz + (k - sgnt[sgnk])*nxx*nzz];
                        
                float tnve = T[(i - sgnt[sgni]) + (j - sgnt[sgnj])*nzz + (k - sgnt[sgnk])*nxx*nzz];

                t1D1 = tv + dz * min(S[i1 + max(j-1,1)*nzz   + max(k-1,1)*nxx*nzz], 
                                 min(S[i1 + max(j-1,1)*nzz   + min(k,nyy-1)*nxx*nzz], 
                                 min(S[i1 + min(j,nxx-1)*nzz + max(k-1,1)*nxx*nzz],
                                     S[i1 + min(j,nxx-1)*nzz + min(k,nyy-1)*nxx*nzz])));                                     

                t1D2 = te + dx * min(S[max(i-1,1)   + j1*nzz + max(k-1,1)*nxx*nzz], 
                                 min(S[min(i,nzz-1) + j1*nzz + max(k-1,1)*nxx*nzz],
                                 min(S[max(i-1,1)   + j1*nzz + min(k,nyy-1)*nxx*nzz], 
                                     S[min(i,nzz-1) + j1*nzz + min(k,nyy-1)*nxx*nzz])));                    

                t1D3 = tn + dy * min(S[max(i-1,1)   + max(j-1,1)*nzz   + k1*nxx*nzz], 
                                 min(S[max(i-1,1)   + min(j,nxx-1)*nzz + k1*nxx*nzz],
                                 min(S[min(i,nzz-1) + max(j-1,1)*nzz   + k1*nxx*nzz], 
                                     S[min(i,nzz-1) + min(j,nxx-1)*nzz + k1*nxx*nzz])));

                t1D = min(t1D1, min(t1D2, t1D3));

                //------------------- 2D operators - 4 points operator ---------------------------------------------------------------------------------------------------
                t2D1 = 1e6; t2D2 = 1e6; t2D3 = 1e6;

                // XZ plane ----------------------------------------------------------------------------------------------------------------------------------------------
                Sref = min(S[i1 + j1*nzz + max(k-1,1)*nxx*nzz], S[i1 + j1*nzz + min(k, nyy-1)*nxx*nzz]);
                
                if ((tv < te + dx*Sref) && (te < tv + dz*Sref))
                {
                    ta = tev + te - tv;
                    tb = tev - te + tv;

                    t2D1 = ((tb*dz2i + ta*dx2i) + sqrtf(4.0f*Sref*Sref*(dz2i + dx2i) - dz2i*dx2i*(ta - tb)*(ta - tb))) / (dz2i + dx2i);
                }

                // YZ plane -------------------------------------------------------------------------------------------------------------------------------------------------------------
                Sref = min(S[i1 + max(j-1,1)*nzz + k1*nxx*nzz], S[i1 + min(j,nxx-1)*nzz + k1*nxx*nzz]);

                if((tv < tn + dy*Sref) && (tn < tv + dz*Sref))
                {
                    ta = tv - tn + tnv;
                    tb = tn - tv + tnv;
                    
                    t2D2 = ((ta*dz2i + tb*dy2i) + sqrtf(4.0f*Sref*Sref*(dz2i + dy2i) - dz2i*dy2i*(ta - tb)*(ta - tb))) / (dz2i + dy2i); 
                }

                // XY plane -------------------------------------------------------------------------------------------------------------------------------------------------------------
                Sref = min(S[max(i-1,1) + j1*nzz + k1*nxx*nzz],S[min(i,nzz-1) + j1*nzz + k1*nxx*nzz]);

                if((te < tn + dy*Sref) && (tn < te + dx*Sref))
                {
                    ta = te - tn + ten;
                    tb = tn - te + ten;

                    t2D3 = ((ta*dx2i + tb*dy2i) + sqrtf(4.0f*Sref*Sref*(dx2i + dy2i) - dx2i*dy2i*(ta - tb)*(ta - tb))) / (dx2i + dy2i);
                }

                t2D = min(t2D1, min(t2D2, t2D3));

                //------------------- 3D operators - 8 point operator ---------------------------------------------------------------------------------------------------
                t3D = 1e6;

                Sref = S[i1 + j1*nzz + k1*nxx*nzz];

                ta = te - 0.5f*tn + 0.5f*ten - 0.5f*tv + 0.5f*tev - tnv + tnve;
                tb = tv - 0.5f*tn + 0.5f*tnv - 0.5f*te + 0.5f*tev - ten + tnve;
                tc = tn - 0.5f*te + 0.5f*ten - 0.5f*tv + 0.5f*tnv - tev + tnve;

                if (min(t1D, t2D) > max(tv, max(te, tn)))
                {
                    t2 = 9.0f*Sref*Sref*dsum; 
                    
                    t3 = dz2dx2*(ta - tb)*(ta - tb) + dz2dy2*(tb - tc)*(tb - tc) + dx2dy2*(ta - tc)*(ta - tc);
                    
                    if (t2 >= t3)
                    {
                        t1 = tb*dz2i + ta*dx2i + tc*dy2i;        
                        
                        t3D = (t1 + sqrtf(t2 - t3)) / dsum;
                    }
                }

		        T[ijk] = min(T[ijk], min(t1D, min(t2D, t3D)));
            }
        }
    }
}

__global__ void apply_source(float * Txx, float * Tyy, float * Tzz, float * skw, float * wavelet, int sIdx, int sIdy, int sIdz, int tId, int nxx, int nzz, float dx, float dy, float dz)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    int k = threadIdx.z + blockIdx.z * blockDim.z;

    int zi = sIdz + (i - 3);
    int xi = sIdx + (j - 3);
    int yi = sIdy + (k - 3);

    int index = zi + xi*nzz + yi*nxx*nzz;
        
    Txx[index] += skw[i + j*DGS + k*DGS*DGS]*wavelet[tId] / (dx*dy*dz);
    Tyy[index] += skw[i + j*DGS + k*DGS*DGS]*wavelet[tId] / (dx*dy*dz);
    Tzz[index] += skw[i + j*DGS + k*DGS*DGS]*wavelet[tId] / (dx*dy*dz);           
}

__global__ void solve_8E2T_velocity(float * Vx, float * Vy, float * Vz, float * Txx, float * Tyy, float * Tzz, float * Txz, 
                                    float * Tyz, float * Txy, float * T, float * B, float * damp1D, float * damp2D, float * damp3D, 
                                    float dx, float dy, float dz, float dt, int tId, int tlag, int nxx, int nyy, int nzz, int nb)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    const float FDM1 = 6.97545e-4f; 
    const float FDM2 = 9.57031e-3f; 
    const float FDM3 = 7.97526e-2f; 
    const float FDM4 = 1.19628906f;     

    const float inv_dx = 1.0f / dx;
    const float inv_dy = 1.0f / dy;
    const float inv_dz = 1.0f / dz;

    const size_t nxx_nzz = nxx*nzz;

    int k = (int) (index / nxx_nzz);         
    int j = (int) (index - k*nxx_nzz) / nzz;   
    int i = (int) (index - j*nzz - k*nxx_nzz); 
    
    size_t bsi = i, bsj = j*nzz, bsk = k*nxx_nzz;  

    size_t ip1 = i+1, ip2 = i+2, ip3 = i+3, ip4 = i+4;
    size_t im1 = i-1, im2 = i-2, im3 = i-3, im4 = i-4;

    size_t jp1 = (j+1)*nzz, jp2 = (j+2)*nzz, jp3 = (j+3)*nzz, jp4 = (j+4)*nzz;
    size_t jm1 = (j-1)*nzz, jm2 = (j-2)*nzz, jm3 = (j-3)*nzz, jm4 = (j-4)*nzz;

    size_t kp1 = (k+1)*nxx_nzz, kp2 = (k+2)*nxx_nzz, kp3 = (k+3)*nxx_nzz, kp4 = (k+4)*nxx_nzz;
    size_t km1 = (k-1)*nxx_nzz, km2 = (k-2)*nxx_nzz, km3 = (k-3)*nxx_nzz, km4 = (k-4)*nxx_nzz;

    if((i >= 4) && (i < nzz-4) && (j >= 4) && (j < nxx-4) && (k >= 4) && (k < nyy-4)) 
    {
        if (T[index] < (float)(tId + tlag)*dt)
        {
            const float b  = B[bsi + bsj + bsk];
            const float bi = B[ip1 + bsj + bsk];
            const float bj = B[bsi + jp1 + bsk];
            const float bk = B[bsi + bsj + kp1];

            const float dTxx_dx = (FDM1*(Txx[bsi + jm3 + bsk] - Txx[bsi + jp4 + bsk]) +
                                   FDM2*(Txx[bsi + jp3 + bsk] - Txx[bsi + jm2 + bsk]) +
                                   FDM3*(Txx[bsi + jm1 + bsk] - Txx[bsi + jp2 + bsk]) +
                                   FDM4*(Txx[bsi + jp1 + bsk] - Txx[bsi + bsj + bsk])) * inv_dx;

            const float dTxy_dy = (FDM1*(Txy[bsi + bsj + km4] - Txy[bsi + bsj + kp3]) +
                                   FDM2*(Txy[bsi + bsj + kp2] - Txy[bsi + bsj + km3]) +
                                   FDM3*(Txy[bsi + bsj + km2] - Txy[bsi + bsj + kp1]) +
                                   FDM4*(Txy[bsi + bsj + bsk] - Txy[bsi + bsj + km1])) * inv_dy;

            const float dTxz_dz = (FDM1*(Txz[im4 + bsj + bsk] - Txz[ip3 + bsj + bsk]) +
                                   FDM2*(Txz[ip2 + bsj + bsk] - Txz[im3 + bsj + bsk]) +
                                   FDM3*(Txz[im2 + bsj + bsk] - Txz[ip1 + bsj + bsk]) +
                                   FDM4*(Txz[bsi + bsj + bsk] - Txz[im1 + bsj + bsk])) * inv_dz;

            const float dTxy_dx = (FDM1*(Txy[bsi + jm4 + bsk] - Txy[bsi + jp3 + bsk]) +
                                   FDM2*(Txy[bsi + jp2 + bsk] - Txy[bsi + jm3 + bsk]) +
                                   FDM3*(Txy[bsi + jm2 + bsk] - Txy[bsi + jp1 + bsk]) +
                                   FDM4*(Txy[bsi + bsj + bsk] - Txy[bsi + jm1 + bsk])) * inv_dx;

            const float dTyy_dy = (FDM1*(Tyy[bsi + bsj + km3] - Tyy[bsi + bsj + kp4]) +
                                   FDM2*(Tyy[bsi + bsj + kp3] - Tyy[bsi + bsj + km2]) +
                                   FDM3*(Tyy[bsi + bsj + km1] - Tyy[bsi + bsj + kp2]) +
                                   FDM4*(Tyy[bsi + bsj + kp1] - Tyy[bsi + bsj + bsk])) * inv_dy;

            const float dTyz_dz = (FDM1*(Tyz[im4 + bsj + bsk] - Tyz[ip3 + bsj + bsk]) +
                                   FDM2*(Tyz[ip2 + bsj + bsk] - Tyz[im3 + bsj + bsk]) +
                                   FDM3*(Tyz[im2 + bsj + bsk] - Tyz[ip1 + bsj + bsk]) +
                                   FDM4*(Tyz[bsi + bsj + bsk] - Tyz[im1 + bsj + bsk])) * inv_dz;

            const float dTxz_dx = (FDM1*(Txz[bsi + jm4 + bsk] - Txz[bsi + jp3 + bsk]) +
                                   FDM2*(Txz[bsi + jp2 + bsk] - Txz[bsi + jm3 + bsk]) +
                                   FDM3*(Txz[bsi + jm2 + bsk] - Txz[bsi + jp1 + bsk]) +
                                   FDM4*(Txz[bsi + bsj + bsk] - Txz[bsi + jm1 + bsk])) * inv_dx;

            const float dTyz_dy = (FDM1*(Tyz[bsi + bsj + km4] - Tyz[bsi + bsj + kp3]) +
                                   FDM2*(Tyz[bsi + bsj + kp2] - Tyz[bsi + bsj + km3]) +
                                   FDM3*(Tyz[bsi + bsj + km2] - Tyz[bsi + bsj + kp1]) +
                                   FDM4*(Tyz[bsi + bsj + bsk] - Tyz[bsi + bsj + km1])) * inv_dy;

            const float dTzz_dz = (FDM1*(Tzz[im3 + bsj + bsk] - Tzz[ip4 + bsj + bsk]) +
                                   FDM2*(Tzz[ip3 + bsj + bsk] - Tzz[im2 + bsj + bsk]) +
                                   FDM3*(Tzz[im1 + bsj + bsk] - Tzz[ip2 + bsj + bsk]) +
                                   FDM4*(Tzz[ip1 + bsj + bsk] - Tzz[bsi + bsj + bsk])) * inv_dz;

            const float Bx = 0.5f*(b + bj);
            const float By = 0.5f*(b + bk);
            const float Bz = 0.5f*(b + bi);

            float damper = get_boundary_damper(damp1D, damp2D, damp3D, i, j, k, nxx, nyy, nzz, nb);

            Vx[index] += dt*Bx*(dTxx_dx + dTxy_dy + dTxz_dz); 
            Vy[index] += dt*By*(dTxy_dx + dTyy_dy + dTyz_dz); 
            Vz[index] += dt*Bz*(dTxz_dx + dTyz_dy + dTzz_dz);

            Vx[index] *= damper;
            Vy[index] *= damper;
            Vz[index] *= damper;
            
            Txx[index] *= damper;
            Tyy[index] *= damper;
            Tzz[index] *= damper;
            Txz[index] *= damper;
            Tyz[index] *= damper;
            Txy[index] *= damper;        
        }
    }
}

__global__ void solve_8E2T_pressure(float * Vx, float * Vy, float * Vz, float * Txx, float * Tyy, float * Tzz, float * Txz, 
                                    float * Tyz, float * Txy, float * P, float * T, float * M, float * L, int tId, int tlag, 
                                    float dx, float dy, float dz, float dt, int nxx, int nyy, int nzz)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    const float FDM1 = 6.97545e-4f; 
    const float FDM2 = 9.57031e-3f; 
    const float FDM3 = 7.97526e-2f; 
    const float FDM4 = 1.19628906f;     

    const float inv_dx = 1.0f / dx;
    const float inv_dy = 1.0f / dy;
    const float inv_dz = 1.0f / dz;

    const size_t nxx_nzz = nxx*nzz;

    int k = (int) (index / nxx_nzz);         
    int j = (int) (index - k*nxx_nzz) / nzz;   
    int i = (int) (index - j*nzz - k*nxx_nzz); 
    
    size_t bsi = i, bsj = j*nzz, bsk = k*nxx_nzz;  

    size_t ip1 = i+1, ip2 = i+2, ip3 = i+3, ip4 = i+4;
    size_t im1 = i-1, im2 = i-2, im3 = i-3, im4 = i-4;

    size_t jp1 = (j+1)*nzz, jp2 = (j+2)*nzz, jp3 = (j+3)*nzz, jp4 = (j+4)*nzz;
    size_t jm1 = (j-1)*nzz, jm2 = (j-2)*nzz, jm3 = (j-3)*nzz, jm4 = (j-4)*nzz;

    size_t kp1 = (k+1)*nxx_nzz, kp2 = (k+2)*nxx_nzz, kp3 = (k+3)*nxx_nzz, kp4 = (k+4)*nxx_nzz;
    size_t km1 = (k-1)*nxx_nzz, km2 = (k-2)*nxx_nzz, km3 = (k-3)*nxx_nzz, km4 = (k-4)*nxx_nzz;

    if((i >= 4) && (i < nzz-4) && (j >= 4) && (j < nxx-4) && (k >= 4) && (k < nyy-4)) 
    {
        if (T[index] < (float)(tId + tlag)*dt)
        {
            const float Mu = M[index];
            const float Lbd = L[index];

            const float Mi = M[ip1 + bsj + bsk];
            const float Mj = M[bsi + jp1 + bsk];
            const float Mk = M[bsi + bsj + kp1];

            const float Mij = M[ip1 + jp1 + bsk];
            const float Mjk = M[bsi + jp1 + kp1];
            const float Mik = M[ip1 + bsj + kp1];

            const float L2M = Lbd + 2.0f*Mu;

            const float Mxy = 4.0f/(1.0f/Mu + 1.0f/Mj + 1.0f/Mk + 1.0f/Mjk);
            const float Mxz = 4.0f/(1.0f/Mu + 1.0f/Mi + 1.0f/Mj + 1.0f/Mij);
            const float Myz = 4.0f/(1.0f/Mu + 1.0f/Mi + 1.0f/Mk + 1.0f/Mik);

            const float dVx_dx = (FDM1*(Vx[bsi + jm4 + bsk] - Vx[bsi + jp3 + bsk]) +
                                  FDM2*(Vx[bsi + jp2 + bsk] - Vx[bsi + jm3 + bsk]) +
                                  FDM3*(Vx[bsi + jm2 + bsk] - Vx[bsi + jp1 + bsk]) +
                                  FDM4*(Vx[bsi + bsj + bsk] - Vx[bsi + jm1 + bsk])) * inv_dx;

            const float dVx_dy = (FDM1*(Vx[bsi + bsj + km3] - Vx[bsi + bsj + kp4]) +
                                  FDM2*(Vx[bsi + bsj + kp3] - Vx[bsi + bsj + km2]) +
                                  FDM3*(Vx[bsi + bsj + km1] - Vx[bsi + bsj + kp2]) +
                                  FDM4*(Vx[bsi + bsj + kp1] - Vx[bsi + bsj + bsk])) * inv_dy;

            const float dVx_dz = (FDM1*(Vx[im3 + bsj + bsk] - Vx[ip4 + bsj + bsk]) +
                                  FDM2*(Vx[ip3 + bsj + bsk] - Vx[im2 + bsj + bsk]) +
                                  FDM3*(Vx[im1 + bsj + bsk] - Vx[ip2 + bsj + bsk]) +
                                  FDM4*(Vx[ip1 + bsj + bsk] - Vx[bsi + bsj + bsk])) * inv_dz;

            const float dVy_dx = (FDM1*(Vy[bsi + jm3 + bsk] - Vy[bsi + jp4 + bsk]) +
                                  FDM2*(Vy[bsi + jp3 + bsk] - Vy[bsi + jm2 + bsk]) +
                                  FDM3*(Vy[bsi + jm1 + bsk] - Vy[bsi + jp2 + bsk]) +
                                  FDM4*(Vy[bsi + jp1 + bsk] - Vy[bsi + bsj + bsk])) * inv_dx;

            const float dVy_dy = (FDM1*(Vy[bsi + bsj + km4] - Vy[bsi + bsj + kp3]) +
                                  FDM2*(Vy[bsi + bsj + kp2] - Vy[bsi + bsj + km3]) +
                                  FDM3*(Vy[bsi + bsj + km2] - Vy[bsi + bsj + kp1]) +
                                  FDM4*(Vy[bsi + bsj + bsk] - Vy[bsi + bsj + km1])) * inv_dy;

            const float dVy_dz = (FDM1*(Vy[im3 + bsj + bsk] - Vy[ip4 + bsj + bsk]) +
                                  FDM2*(Vy[ip3 + bsj + bsk] - Vy[im2 + bsj + bsk]) +
                                  FDM3*(Vy[im1 + bsj + bsk] - Vy[ip2 + bsj + bsk]) +
                                  FDM4*(Vy[ip1 + bsj + bsk] - Vy[bsi + bsj + bsk])) * inv_dz;

            const float dVz_dx = (FDM1*(Vz[bsi + jm3 + bsk] - Vz[bsi + jp4 + bsk]) +
                                  FDM2*(Vz[bsi + jp3 + bsk] - Vz[bsi + jm2 + bsk]) +
                                  FDM3*(Vz[bsi + jm1 + bsk] - Vz[bsi + jp2 + bsk]) +
                                  FDM4*(Vz[bsi + jp1 + bsk] - Vz[bsi + bsj + bsk])) * inv_dx;

            const float dVz_dy = (FDM1*(Vz[bsi + bsj + km3] - Vz[bsi + bsj + kp4]) +
                                  FDM2*(Vz[bsi + bsj + kp3] - Vz[bsi + bsj + km2]) +
                                  FDM3*(Vz[bsi + bsj + km1] - Vz[bsi + bsj + kp2]) +
                                  FDM4*(Vz[bsi + bsj + kp1] - Vz[bsi + bsj + bsk])) * inv_dy;

            const float dVz_dz = (FDM1*(Vz[im4 + bsj + bsk] - Vz[ip3 + bsj + bsk]) +
                                  FDM2*(Vz[ip2 + bsj + bsk] - Vz[im3 + bsj + bsk]) +
                                  FDM3*(Vz[im2 + bsj + bsk] - Vz[ip1 + bsj + bsk]) +
                                  FDM4*(Vz[bsi + bsj + bsk] - Vz[im1 + bsj + bsk])) * inv_dz;
        
            Txx[index] += dt*(L2M*dVx_dx + Lbd*(dVy_dy + dVz_dz));
            Tyy[index] += dt*(L2M*dVy_dy + Lbd*(dVx_dx + dVz_dz));
            Tzz[index] += dt*(L2M*dVz_dz + Lbd*(dVx_dx + dVy_dy));                    

            Txy[index] += dt*Mxy*(dVx_dy + dVy_dx);
            Txz[index] += dt*Mxz*(dVx_dz + dVz_dx);
            Tyz[index] += dt*Myz*(dVy_dz + dVz_dy);

            P[index] = -(Txx[index] + Tyy[index] + Tzz[index]) / 3.0f;
        }
    }
}

__global__ void get_seismogram_GPU(float * Ps, float * Vx, float * Vy, float * Vz, int * rIdx, int * rIdy, int * rIdz, float * rkwPs, 
                                   float * rkwVx, float * rkwVy, float * rkwVz, float * seism_Ps, float * seism_Vx, float * seism_Vy, 
                                   float * seism_Vz, int nrec, int tId, int tlag, int nt, int nxx, int nzz)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if ((index < nrec) && (tId >= tlag))
    {        
        int base_rec = index*DGS*DGS*DGS;

        for (int k = 0; k < DGS; k++)
        {
            int yi = rIdy[index] + k - 3;
            int base_y = yi*nxx*nzz;
            int base_k = k*DGS*DGS;

            for (int j = 0; j < DGS; j++)
            {
                int xi = rIdx[index] + j - 3;
                int base_x = xi*nzz;
                int base_j = j*DGS;

                for (int i = 0; i < DGS; i++)
                {
                    int zi = rIdz[index] + i - 3;

                    int seisId = (tId - tlag) + index*nt;
                    int waveId = zi + base_x + base_y;
                    int weightId = i + base_j + base_k + base_rec;

                    seism_Ps[seisId] += rkwPs[weightId]*Ps[waveId];
                    seism_Vx[seisId] += rkwVx[weightId]*Vx[waveId];
                    seism_Vy[seisId] += rkwVy[weightId]*Vy[waveId];
                    seism_Vz[seisId] += rkwVz[weightId]*Vz[waveId];
                }
            }
        }
    }
}

__device__ float get_boundary_damper(float * damp1D, float * damp2D, float * damp3D, int i, int j, int k, int nxx, int nyy, int nzz, int nabc)
{
    float damper;

    // global case
    if ((i >= nabc) && (i < nzz-nabc) && (j >= nabc) && (j < nxx-nabc) && (k >= nabc) && (k < nyy-nabc))
    {
        damper = 1.0f;
    }

    // 1D damping
    else if((i < nabc) && (j >= nabc) && (j < nxx-nabc) && (k >= nabc) && (k < nyy-nabc)) 
    {
        damper = damp1D[i];
    }         
    else if((i >= nzz-nabc) && (i < nzz) && (j >= nabc) && (j < nxx-nabc) && (k >= nabc) && (k < nyy-nabc)) 
    {
        damper = damp1D[nabc-(i-(nzz-nabc))-1];
    }         
    else if((i >= nabc) && (i < nzz-nabc) && (j >= 0) && (j < nabc) && (k >= nabc) && (k < nyy-nabc)) 
    {
        damper = damp1D[j];
    }
    else if((i >= nabc) && (i < nzz-nabc) && (j >= nxx-nabc) && (j < nxx) && (k >= nabc) && (k < nyy-nabc)) 
    {
        damper = damp1D[nabc-(j-(nxx-nabc))-1];
    }
    else if((i >= nabc) && (i < nzz-nabc) && (j >= nabc) && (j < nxx-nabc) && (k >= 0) && (k < nabc)) 
    {
        damper = damp1D[k];
    }
    else if((i >= nabc) && (i < nzz-nabc) && (j >= nabc) && (j < nxx-nabc) && (k >= nyy-nabc) && (k < nyy)) 
    {
        damper = damp1D[nabc-(k-(nyy-nabc))-1];
    }

    // 2D damping 
    else if((i >= nabc) && (i < nzz-nabc) && (j >= 0) && (j < nabc) && (k >= 0) && (k < nabc))
    {
        damper = damp2D[j + k*nabc];
    }
    else if((i >= nabc) && (i < nzz-nabc) && (j >= nxx-nabc) && (j < nxx) && (k >= 0) && (k < nabc))
    {
        damper = damp2D[nabc-(j-(nxx-nabc))-1 + k*nabc];
    }
    else if((i >= nabc) && (i < nzz-nabc) && (j >= 0) && (j < nabc) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp2D[j + (nabc-(k-(nyy-nabc))-1)*nabc];
    }
    else if((i >= nabc) && (i < nzz-nabc) && (j >= nxx-nabc) && (j < nxx) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp2D[nabc-(j-(nxx-nabc))-1 + (nabc-(k-(nyy-nabc))-1)*nabc];
    }

    else if((i >= 0) && (i < nabc) && (j >= nabc) && (j < nxx-nabc) && (k >= 0) && (k < nabc))
    {
        damper = damp2D[i + k*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= nabc) && (j < nxx-nabc) && (k >= 0) && (k < nabc))
    {
        damper = damp2D[nabc-(i-(nzz-nabc))-1 + k*nabc];
    }
    else if((i >= 0) && (i < nabc) && (j >= nabc) && (j < nxx-nabc) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp2D[i + (nabc-(k-(nyy-nabc))-1)*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= nabc) && (j < nxx-nabc) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp2D[nabc-(i-(nzz-nabc))-1 + (nabc-(k-(nyy-nabc))-1)*nabc];
    }

    else if((i >= 0) && (i < nabc) && (j >= 0) && (j < nabc) && (k >= nabc) && (k < nyy-nabc))
    {
        damper = damp2D[i + j*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= 0) && (j < nabc) && (k >= nabc) && (k < nyy-nabc))
    {
        damper = damp2D[nabc-(i-(nzz-nabc))-1 + j*nabc];
    }
    else if((i >= 0) && (i < nabc) && (j >= nxx-nabc) && (j < nxx) && (k >= nabc) && (k < nyy-nabc))
    {
        damper = damp2D[i + (nabc-(j-(nxx-nabc))-1)*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= nxx-nabc) && (j < nxx) && (k >= nabc) && (k < nyy-nabc))
    {
        damper = damp2D[nabc-(i-(nzz-nabc))-1 + (nabc-(j-(nxx-nabc))-1)*nabc];
    }

    // 3D damping
    else if((i >= 0) && (i < nabc) && (j >= 0) && (j < nabc) && (k >= 0) && (k < nabc))
    {
        damper = damp3D[i + j*nabc + k*nabc*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= 0) && (j < nabc) && (k >= 0) && (k < nabc))
    {
        damper = damp3D[nabc-(i-(nzz-nabc))-1 + j*nabc + k*nabc*nabc];
    }
    else if((i >= 0) && (i < nabc) && (j >= nxx-nabc) && (j < nxx) && (k >= 0) && (k < nabc))
    {
        damper = damp3D[i + (nabc-(j-(nxx-nabc))-1)*nabc + k*nabc*nabc];
    }
    else if((i >= 0) && (i < nabc) && (j >= 0) && (j < nabc) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp3D[i + j*nabc + (nabc-(k-(nyy-nabc))-1)*nabc*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= nxx-nabc) && (j < nxx) && (k >= 0) && (k < nabc))
    {
        damper = damp3D[nabc-(i-(nzz-nabc))-1 + (nabc-(j-(nxx-nabc))-1)*nabc + k*nabc*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= 0) && (j < nabc) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp3D[nabc-(i-(nzz-nabc))-1 + j*nabc + (nabc-(k-(nyy-nabc))-1)*nabc*nabc];
    }
    else if((i >= 0) && (i < nabc) && (j >= nxx-nabc) && (j < nxx) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp3D[i + (nabc-(j-(nxx-nabc))-1)*nabc + (nabc-(k-(nyy-nabc))-1)*nabc*nabc];
    }
    else if((i >= nzz-nabc) && (i < nzz) && (j >= nxx-nabc) && (j < nxx) && (k >= nyy-nabc) && (k < nyy))
    {
        damper = damp3D[nabc-(i-(nzz-nabc))-1 + (nabc-(j-(nxx-nabc))-1)*nabc + (nabc-(k-(nyy-nabc))-1)*nabc*nabc];
    }

    return damper;
}
