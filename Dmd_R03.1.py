# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
DMD - Plots error for each time step - FEniCS Data
Considers only pressure
'''

# ----------------------------------------------------------- #

from pydmd import DMD
import matplotlib.pyplot as plt
import h5py
import meshio
import os
import numpy as np

# ------------------- Parameter inputs ---------------------- #

ti = 1                  # Initial timestep read
tf = 5000               # Final timestep read
par_svd = 20            # SVD rank
par_tlsq = par_svd      # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
Pressure_modes = 0      # Run pressure dmd modes? 1 = Y, 0 = N
Pressure_snaps = 1      # Run pressure dmd reconstruction? 1 = Y, 0 = N
Velocity_modes = 0      # Run velocity dmd modes? 1 = Y, 0 = N
Velocity_snaps = 0      # Run velocity dmd reconstruction? 1 = Y, 0 = N

# ------------------------- Data ---------------------------- #

Pressure_data_code = 'f_26'
Velocity_data_code = 'f_20'
Pressure_mesh_path = 'Cilindro_hdmf/Mesh_data_pressure.vtk'
Pressure_data_path = 'Cilindro_hdmf/solution_p.h5'
Velocity_mesh_path = 'Cilindro_hdmf/Mesh_data_velocity.vtk'
Velocity_data_path = 'Cilindro_hdmf/solution_u.h5'

# ----------------------- Function--------------------------- #

def read_h5_libmesh(filename, dataset):
    """
    Function used to read nodal values from H5 files.

    Parameters
    ----------
    filename : str
        String containing the filename for reading files in h5 (libMesh and EdgeCFD).
    dataset : str
        String containing the dataset desired.

    Returns
    -------
    array : np.array
        Numpy array containing nodal values.
    """
    h5_file = h5py.File(filename, "r")
    data = h5_file[(dataset)]
    data_array = np.array(data, copy=True)
    h5_file.close()
    return data_array

# ----------------- Reading pressure data ------------------- #

current_t = 0 


mesh_pressure = meshio.read(Pressure_mesh_path)
pressure = mesh_pressure.point_data[Pressure_data_code]
print('Pressure data shape: ', pressure.shape)

num_nodes = pressure.shape[0]
num_time_steps = tf - ti

snapshots_p = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    snapshots = read_h5_libmesh(Pressure_data_path, f'VisualisationVector/{t}')
    print(f'Reading time step number {t}')
    snapshots_p[:, current_t] = snapshots[:, 0]
    current_t = current_t + 1

print(f'{snapshots_p.shape[1]} pressure snapshots were read')
print()

# ---------------------- Pressure DMD ----------------------- #

N_total = tf - ti
N_dataset = np.arange(ti, tf)
Error_dataset_p = np.zeros(N_total)

dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
dmd.fit(snapshots_p)
print()

print('DMD reconstruction matrix shape:')
print(dmd.reconstructed_data.real.T.shape)

for t in range(0, tf-ti):
    print(f'Analysing dmd timestep number {t}')
    E = np.linalg.norm(snapshots_p[:, t:t+1]-dmd.reconstructed_data.real[:, t:t+1], 'fro')/np.linalg.norm(snapshots_p[:, t:t+1], 'fro')
    print(f'Error for dt {t}: {E}')
    Error_dataset_p[t] = E
print()

plt.plot(N_dataset[10:], Error_dataset_p[10:], color="blue")
plt.xlabel('timestep')
plt.ylabel('Error')
plt.title('Error x timestep')
plt.savefig(f'Error x timestep - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}')



