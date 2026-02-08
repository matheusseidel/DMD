# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
DMD - Generates the error for each node in the domain (map error) - FEniCS Data
Considers pressure and longitudinal velocity
'''

# ----------------------------------------------------------- #

from pydmd import DMD
import h5py
import meshio
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy
from pydmd.plotter import plot_eigs

# ------------------- Parameter inputs ---------------------- #

ti = 10                 # Initial timestep read
tf = 5000               # Final timestep read
par_svd = 100            # SVD rank
par_tlsq = 100           # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)

# ------------------------- Data ---------------------------- #

Pressure_data_code = 'f_26'
Velocity_data_code = 'f_20'
Pressure_mesh_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/Mesh_data_pressure.vtk'
Pressure_data_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/solution_p.h5'
Velocity_mesh_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/Mesh_data_velocity.vtk'
Velocity_data_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/solution_u.h5'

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

dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
dmd.fit(snapshots_p)
print()

print('DMD reconstruction matrix shape:')
print(dmd.reconstructed_data.real.shape)
print()

error_raw = np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1, keepdims=True) / \
            np.linalg.norm(snapshots_p, axis=1, keepdims=True)
error = np.nan_to_num(error_raw.flatten(), nan=0.0)

mesh_pressure.point_data[Pressure_data_code] = error
mesh_pressure.write(f'Error_point-p.vtk')

print('Erros tratados (NaN -> 0.0):')
print(error)

# ----------------- Reading velocity data ------------------- #

current_t = 0 

mesh_velocity = meshio.read(Velocity_mesh_path)
velocity = mesh_velocity.point_data[Velocity_data_code]
print('Pressure data shape: ', velocity.shape)

num_nodes = velocity.shape[0]
num_time_steps = tf - ti

snapshots_v = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    snapshots = read_h5_libmesh(Velocity_data_path, f'VisualisationVector/{t}')
    print(f'Reading time step number {t}')
    snapshots_v[:, current_t] = snapshots[:, 0]
    current_t = current_t + 1

print(f'{snapshots_v.shape[1]} velocity snapshots were read')

print()

# ---------------------- Velocity DMD ----------------------- #

dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
dmd.fit(snapshots_v)
print()

print('DMD reconstruction matrix shape:')
print(dmd.reconstructed_data.real.shape)
print()

error_raw_v = np.linalg.norm(snapshots_v - dmd.reconstructed_data.real, axis=1, keepdims=True) / \
            np.linalg.norm(snapshots_v, axis=1, keepdims=True)
error_v = np.nan_to_num(error_raw_v.flatten(), nan=0.0)

mesh_velocity.point_data[Velocity_data_code] = error_v
mesh_velocity.write(f'Error_point-v.vtk')

print('Erros tratados (NaN -> 0.0):')
print(error_v)


'''
# ------------------------------- #

error = np.zeros((num_nodes, 1))

for i in range(0, num_nodes):
    E_i = np.linalg.norm(snapshots_p[i:i+1, :]-dmd.reconstructed_data.real[i:i+1, :], 'fro')/np.linalg.norm(snapshots_p[i:i+1, :], 'fro')
    error[i] = E_i
    print(f'Calculating error {i}')

mesh_pressure.point_data[Pressure_data_code] = error
mesh_pressure.write(f'Error_point-p.vtk')

print(error)
'''





'''
As linhas de código a seguir calcularam o erro nó a nó através de outros métodos, mas conduzem à resultados semelhantes

# ------------------------------- #

error = np.zeros((num_nodes, 1))

error = (np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1) / np.linalg.norm(snapshots_p, axis=1))[:, np.newaxis]

mesh_pressure.point_data[Pressure_data_code] = error
mesh_pressure.write(f'Error_point-p2.vtk')

print(error)

# ------------------------------- #

norm_orig = np.linalg.norm(snapshots_p, axis=1)
norm_diff = np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1)

error = np.divide(norm_diff, norm_orig, out=np.full(num_nodes, np.nan), where=norm_orig != 0)
error = error[:, np.newaxis]  # Para VTK (2446,1)

mesh_pressure.point_data[Pressure_data_code] = error
mesh_pressure.write(f'Error_point-p3.vtk')

print(error)

# ------------------------------- #

error = (np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1) /
         np.linalg.norm(snapshots_p, axis=1))[:, np.newaxis]
error[np.isnan(error)] = 1.0  # 100% erro em nós zero

mesh_pressure.point_data[Pressure_data_code] = error
mesh_pressure.write(f'Error_point-p4.vtk')

print(error)
'''