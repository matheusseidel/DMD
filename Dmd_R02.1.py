# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
DMD - Plots Error x Rank - FEniCS Data
Also plots Time elapsed x Rank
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
import time

# ------------------- Parameter inputs ---------------------- #

ti = 10  # Initial timestep read
tf = 5000  # Final timestep read
par_exact = True  # Exact (boolean)
par_opt = True  # Opt (boolean)

r_i = 1    # Initial number of rank
r_f = 801  # Final number of rank
r_step = 10  # Step increment for rank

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

N_dataset = np.arange(r_i, r_f, r_step)
N_total = len(N_dataset)
Error_dataset_p = np.zeros(N_total)
Time_dataset_p = np.zeros(N_total)

for i, r in enumerate(N_dataset):
    par_svd = r
    par_tlsq = par_svd
    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    start_time = time.time()
    dmd.fit(snapshots_p)
    elapsed_time = time.time() - start_time
    E = np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, 'fro') / np.linalg.norm(snapshots_p, 'fro')
    print(f'Pressure - Error for rank {r}: {E}')
    print(f'Pressure - Time for rank {r}: {elapsed_time} seconds')
    Error_dataset_p[i] = E
    Time_dataset_p[i] = elapsed_time


# Plot Error x SVD Rank (Pressure)

plt.figure()
plt.plot(N_dataset, Error_dataset_p, color="blue", label='Error')
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Pressure: Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Error x SVD Rank - P_{r_i}-{r_f}_step{r_step}')

# Plot Error x SVD Rank (Pressure) as log

plt.figure()
plt.plot(N_dataset, Error_dataset_p, color="blue", label='Error')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Pressure: Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Error x SVD Rank - P_{r_i}-{r_f}_step{r_step}_log')

# Plot Time x SVD Rank (Pressure)

plt.figure()
plt.plot(N_dataset, Time_dataset_p, color="green", label='Time (s)')
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 100)
plt.title('Pressure: Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Time x SVD Rank - P_{r_i}-{r_f}_step{r_step}')

# Plot Time x SVD Rank (Pressure) as log

plt.figure()
plt.plot(N_dataset, Time_dataset_p, color="green", label='Time (s)')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 100)
plt.title('Pressure: Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Time x SVD Rank - P_{r_i}-{r_f}_step{r_step}_log')

# Plot combined Error and Time vs SVD Rank (Pressure)

fig, ax1 = plt.subplots()
ax1.set_xlabel('SVD Rank')
ax1.set_ylabel('Error', color='blue')
lns1 = ax1.plot(N_dataset, Error_dataset_p, color='blue', label='Error')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(False)
ax2 = ax1.twinx()
ax2.set_ylabel('Time (s)', color='green')
lns2 = ax2.plot(N_dataset, Time_dataset_p, color='green', label='Time (s)')
ax2.tick_params(axis='y', labelcolor='green')
ax2.set_ylim(0, 100)
lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Pressure: Error and Time vs SVD Rank')
plt.savefig(f'Error_Time x SVD Rank - P_{r_i}-{r_f}_step{r_step}')

# Plot combined Error and Time vs SVD Rank (Pressure) as log

fig, ax1 = plt.subplots()
ax1.set_xlabel('SVD Rank')
ax1.set_yscale('log')
ax1.set_ylabel('Error', color='blue')
lns1 = ax1.plot(N_dataset, Error_dataset_p, color='blue', label='Error')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(False)
ax2 = ax1.twinx()
ax2.set_ylabel('Time (s)', color='green')
lns2 = ax2.plot(N_dataset, Time_dataset_p, color='green', label='Time (s)')
ax2.tick_params(axis='y', labelcolor='green')
ax2.set_ylim(0, 100)
lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Pressure: Error and Time vs SVD Rank')
plt.savefig(f'Error_Time x SVD Rank - P_{r_i}-{r_f}_step{r_step}_log')

# ----------------- Reading velocity data ------------------- #

current_t = 0

mesh_velocity = meshio.read(Velocity_mesh_path)
velocity = mesh_velocity.point_data[Velocity_data_code]
print('Velocity data shape: ', velocity.shape)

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

Error_dataset_v = np.zeros(N_total)
Time_dataset_v = np.zeros(N_total)

for i, r in enumerate(N_dataset):
    par_svd = r
    par_tlsq = par_svd
    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    start_time = time.time()
    dmd.fit(snapshots_v)
    elapsed_time = time.time() - start_time
    E = np.linalg.norm(snapshots_v - dmd.reconstructed_data.real, 'fro') / np.linalg.norm(snapshots_v, 'fro')
    print(f'Velocity - Error for rank {r}: {E}')
    print(f'Velocity - Time for rank {r}: {elapsed_time} seconds')
    Error_dataset_v[i] = E
    Time_dataset_v[i] = elapsed_time

# Plot Error x SVD Rank (Velocity)

plt.figure()
plt.plot(N_dataset, Error_dataset_v, color="blue", label='Error')
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Velocity: Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Error x SVD Rank - V_{r_i}-{r_f}_step{r_step}')

# Plot Error x SVD Rank (Velocity) as log

plt.figure()
plt.plot(N_dataset, Error_dataset_v, color="blue", label='Error')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Velocity: Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Error x SVD Rank - V_{r_i}-{r_f}_step{r_step}_log')

# Plot Time x SVD Rank (Velocity)

plt.figure()
plt.plot(N_dataset, Time_dataset_v, color="green", label='Time (s)')
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 100)
plt.title('Velocity: Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Time x SVD Rank - V_{r_i}-{r_f}_step{r_step}')

# Plot Time x SVD Rank (Velocity) as log

plt.figure()
plt.plot(N_dataset, Time_dataset_v, color="green", label='Time (s)')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 100)
plt.title('Velocity: Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig(f'Time x SVD Rank - V_{r_i}-{r_f}_step{r_step}_log')

# Plot combined Error and Time vs SVD Rank (Velocity)

fig, ax1 = plt.subplots()
ax1.set_xlabel('SVD Rank')
ax1.set_ylabel('Error', color='blue')
lns1 = ax1.plot(N_dataset, Error_dataset_v, color='blue', label='Error')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(False)
ax2 = ax1.twinx()
ax2.set_ylabel('Time (s)', color='green')
lns2 = ax2.plot(N_dataset, Time_dataset_v, color='green', label='Time (s)')
ax2.tick_params(axis='y', labelcolor='green')
ax2.set_ylim(0, 100)
lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Velocity: Error and Time vs SVD Rank')
plt.savefig(f'Error_Time x SVD Rank - V_{r_i}-{r_f}_step{r_step}')

# Plot combined Error and Time vs SVD Rank (Velocity) as log

fig, ax1 = plt.subplots()
ax1.set_xlabel('SVD Rank')
ax1.set_yscale('log')
ax1.set_ylabel('Error', color='blue')
lns1 = ax1.plot(N_dataset, Error_dataset_v, color='blue', label='Error')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(False)
ax2 = ax1.twinx()
ax2.set_ylabel('Time (s)', color='green')
lns2 = ax2.plot(N_dataset, Time_dataset_v, color='green', label='Time (s)')
ax2.tick_params(axis='y', labelcolor='green')
ax2.set_ylim(0, 100)
lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Velocity: Error and Time vs SVD Rank')
plt.savefig(f'Error_Time x SVD Rank - V_{r_i}-{r_f}_step{r_step}_log')
