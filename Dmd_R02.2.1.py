# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
DMD - Plots Error x Rank - EdgeCFD Data
Also plots Time elapsed x Rank
Considers only pressure
'''

from pydmd import DMD
import h5py
import meshio
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy
from pydmd.plotter import plot_eigs
import time

def safe_relative_error(original, recon):
    """Erro Frobenius relativo robusto: trata zero-norma, NaN/Inf."""
    residuo_norm = np.linalg.norm(original - recon, 'fro')
    orig_norm = np.linalg.norm(original, 'fro')
    if orig_norm == 0:
        return 0.0
    ratio = residuo_norm / orig_norm
    return np.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=1.0)  # Máx erro=1 se inválido

# ------------------- Parameter inputs ---------------------- #

ti = 100                 # Initial timestep read
tf = 1195                # Final timestep read
par_exact = True         # Exact (boolean)
par_opt = True           # Opt (boolean)

r_i = 1                 # Initial number of rank
r_f = 801                # Final number of rank
r_step = 30              # Step increment for rank

# ----------------- Reading pressure data ------------------- #

current_t = 0 

mesh_pressure = meshio.read('C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk/Data_0.vtk')
pressure = mesh_pressure.point_data['pressure']
print('Pressure data shape: ', pressure.shape)

num_nodes = pressure.shape[0]
num_time_steps = tf - ti


snapshots_p = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    mesh_pressure_t = meshio.read(f'C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk/Data_{t}.vtk')
    snapshots = mesh_pressure_t.point_data['pressure']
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

    #E = np.linalg.norm(snapshots_p-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_p, 'fro')
    E = safe_relative_error(snapshots_p, dmd.reconstructed_data.real)
    print(f'Error for rank {r}: {E}')
    print(f'Time for rank {r}: {elapsed_time} seconds')
    Error_dataset_p[i] = E
    Time_dataset_p[i] = elapsed_time

print()
print(N_dataset)
print()
print(Error_dataset_p)
print()
print(Time_dataset_p)

# Plot Error x SVD Rank
plt.figure()
plt.plot(N_dataset, Error_dataset_p, color="blue", label='Error')
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error x SVD Rank - P_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Error x SVD Rank as log
plt.figure()
plt.plot(N_dataset, Error_dataset_p, color="blue", label='Error')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error x SVD Rank - P_{}_{}_step{}_log'.format(r_i, r_f, r_step))

# Plot Time x SVD Rank
plt.figure()
plt.plot(N_dataset, Time_dataset_p, color="green", label='Time (s)')
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 300)
plt.title('Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Time x SVD Rank - P_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Time x SVD Rank as log
plt.figure()
plt.plot(N_dataset, Time_dataset_p, color="green", label='Time (s)')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 300)
plt.title('Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Time x SVD Rank - P_{}_{}_step{}_log'.format(r_i, r_f, r_step))

# Plot Error and Time vs SVD Rank with two y-axes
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
ax2.set_ylim(0, 300)

lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Error and Time vs SVD Rank')
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error_Time x SVD Rank - P_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Error and Time vs SVD Rank with two y-axes as log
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
ax2.set_ylim(0, 300)

lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Error and Time vs SVD Rank')
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error_Time x SVD Rank - P_{}_{}_step{}_log'.format(r_i, r_f, r_step))

