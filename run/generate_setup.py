import numpy as np

# Model aspects

nx = 501
ny = 501
nz = 201

dx = 10.0
dy = 10.0
dz = 10.0

vp = np.array([1500, 1800, 2000]) 
vs = np.array([   0, 1060, 1180]) 
ro = np.array([1000, 2400, 2450]) 
z = np.array([  700, 1000]) 

# Acquisition Goemetry

nsx = 1        
nsy = 1        
 
nrx = 100      
nry = 100        

sx_beg = 2500   
sx_end = 2500   

sy_beg = 2500  
sy_end = 2500  

rx_beg = 25    
rx_end = 4975  

ry_beg = 25    
ry_end = 4975  

sz = 100          
rz = 10         

# End of user area

sx, sy = np.meshgrid(np.linspace(sx_beg, sx_end, nsx), 
                     np.linspace(sy_beg, sy_end, nsy))

rx, ry = np.meshgrid(np.linspace(rx_beg, rx_end, nrx), 
                     np.linspace(ry_beg, ry_end, nry))

ns = nsx*nsy
nr = nrx*nry

SPS = np.zeros((ns, 3), dtype = float)
RPS = np.zeros((nr, 3), dtype = float)

SPS[:,0] = np.reshape(sx, [ns], order = "F")
SPS[:,1] = np.reshape(sy, [ns], order = "F")
SPS[:,2] = np.zeros(ns) + sz

RPS[:,0] = np.reshape(rx, [nr], order = "F")
RPS[:,1] = np.reshape(ry, [nr], order = "F")
RPS[:,2] = np.zeros(nr) + rz

path_SPS = "../inputs/geometry/test_SPS.txt"
path_RPS = "../inputs/geometry/test_RPS.txt"

np.savetxt(path_SPS, SPS, fmt = "%.2f", delimiter = ",")
np.savetxt(path_RPS, RPS, fmt = "%.2f", delimiter = ",")

Vp = np.zeros((nz, nx, ny)) 
Vs = np.zeros((nz, nx, ny)) 
Ro = np.zeros((nz, nx, ny)) 

for i in range(len(vp)):
    
    layer = int(np.sum(z[:i])/dz)

    Vp[layer:] = vp[i]
    Vs[layer:] = vs[i]
    Ro[layer:] = ro[i]

Vp.flatten("F").astype(np.float32, order = "F").tofile("../inputs/models/test_vp.bin")
Vs.flatten("F").astype(np.float32, order = "F").tofile("../inputs/models/test_vs.bin")
Ro.flatten("F").astype(np.float32, order = "F").tofile("../inputs/models/test_ro.bin")
