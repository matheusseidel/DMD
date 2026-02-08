# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
DMD - Plots Error x Rank - EdgeCFD Data
Also plots Time elapsed x Rank
Considers only velocity - Snapshot as Va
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

r_i = 1                  # Initial number of rank
r_f = 801                # Final number of rank
r_step = 30              # Step increment for rank

# ----------------- Reading velocity data ------------------- #

current_t = 0 

mesh_velocity = meshio.read('C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_0.vtk')
velocity = mesh_velocity.point_data['velocity']
print('Velocity data shape: ', velocity.shape)

nodes = velocity.shape[0]
num_nodes = 3*nodes
num_time_steps = tf - ti

snapshots_v = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    mesh_velocity_t = meshio.read(f'C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_{t}.vtk')
    snapshots = mesh_velocity_t.point_data['velocity']
    print(f'Reading time step number {t}')
    snapshots_v[0:nodes, current_t] = snapshots[:, 0]
    snapshots_v[nodes:2*nodes, current_t] = snapshots[:, 1]
    snapshots_v[2*nodes:3*nodes, current_t] = snapshots[:, 2]
    current_t = current_t + 1

print(f'{snapshots_v.shape[1]} velocity snapshots were read')
print()

# ---------------------- Velocity DMD ----------------------- #

N_dataset = np.arange(r_i, r_f, r_step)
N_total = len(N_dataset)
Error_dataset_v = np.zeros(N_total)
Time_dataset_v = np.zeros(N_total)

for i, r in enumerate(N_dataset):
    par_svd = r
    par_tlsq = par_svd

    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    start_time = time.time()
    dmd.fit(snapshots_v)
    elapsed_time = time.time() - start_time

    #E = np.linalg.norm(snapshots_v-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_v, 'fro')
    E = safe_relative_error(snapshots_v, dmd.reconstructed_data.real)
    print(f'Error for rank {r}: {E}')
    print(f'Time for rank {r}: {elapsed_time} seconds')
    Error_dataset_v[i] = E
    Time_dataset_v[i] = elapsed_time

print()
print(N_dataset)
print()
print(Error_dataset_v)
print()
print(Time_dataset_v)

'''
# Plot Error x SVD Rank
plt.figure()
plt.plot(N_dataset, Error_dataset_v, color="blue", label='Error')
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Error x SVD Rank')
plt.legend()
plt.grid(True)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error x SVD Rank - Va_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Time x SVD Rank
plt.figure()
plt.plot(N_dataset, Time_dataset_v, color="green", label='Time (s)')
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.title('Time (s) x SVD Rank')
plt.legend()
plt.grid(True)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Time x SVD Rank - Va_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Error and Time vs SVD Rank with two y-axes
fig, ax1 = plt.subplots()
ax1.set_xlabel('SVD Rank')
ax1.set_ylabel('Error', color='blue')
lns1 = ax1.plot(N_dataset, Error_dataset_v, color='blue', label='Error')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(True)

ax2 = ax1.twinx()
ax2.set_ylabel('Time (s)', color='green')
lns2 = ax2.plot(N_dataset, Time_dataset_v, color='green', label='Time (s)')
ax2.tick_params(axis='y', labelcolor='green')

lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Error and Time vs SVD Rank')
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error_Time x SVD Rank - Va_{}_{}_step{}'.format(r_i, r_f, r_step))
'''

# Plot Error x SVD Rank
plt.figure()
plt.plot(N_dataset, Error_dataset_v, color="blue", label='Error')
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error x SVD Rank - Va_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Error x SVD Rank as log
plt.figure()
plt.plot(N_dataset, Error_dataset_v, color="blue", label='Error')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Error')
plt.title('Error x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error x SVD Rank - Va_{}_{}_step{}_log'.format(r_i, r_f, r_step))

# Plot Time x SVD Rank
plt.figure()
plt.plot(N_dataset, Time_dataset_v, color="green", label='Time (s)')
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 3000)
plt.title('Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Time x SVD Rank - Va_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Time x SVD Rank as log
plt.figure()
plt.plot(N_dataset, Time_dataset_v, color="green", label='Time (s)')
plt.yscale("log")
plt.xlabel('SVD Rank')
plt.ylabel('Time (s)')
plt.ylim(0, 3000)
plt.title('Time (s) x SVD Rank')
plt.legend()
plt.grid(False)
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Time x SVD Rank - Va_{}_{}_step{}_log'.format(r_i, r_f, r_step))

# Plot Error and Time vs SVD Rank with two y-axes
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
ax2.set_ylim(0, 3000)

lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Error and Time vs SVD Rank')
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error_Time x SVD Rank - Va_{}_{}_step{}'.format(r_i, r_f, r_step))

# Plot Error and Time vs SVD Rank with two y-axes as log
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
ax2.set_ylim(0, 3000)

lns = lns1 + lns2
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc=0)
plt.title('Error and Time vs SVD Rank')
plt.savefig('C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Error_Time x SVD Rank - Va_{}_{}_step{}_log'.format(r_i, r_f, r_step))

