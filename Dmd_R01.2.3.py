# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
Basic DMD - EdgeCFD Data
Runs DMD, saves modes and snaps
Calculates error for t=30, t=150, and [0, tf]
Plots singular values and eigenvalues
Considers only velocity - Runs Va (see below)
There is a parameter dedicated to the output path

Velocity snapshots as such:
[vx1
vx2
vx3
...
vy1
vy2
vy3
...
vz1
vz2
vz3
...]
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
import datetime

# ------------------- Parameter inputs ---------------------- #

ti = 100                # Initial timestep read
tf = 1195               # Final timestep read; max = 1335
par_svd = 100           # SVD rank
par_tlsq = 100          # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
Velocity_modes = 1      # Run velocity dmd modes? 1 = Y, 0 = N
Velocity_snaps = 0      # Run velocity dmd reconstruction? 1 = Y, 0 = N
svdvals_plot = 1        # Plot singular values? 1 = Y, 0 = N
eigenvals_plot = 1      # Save eigenvalues plt? 1 = Y, 0 = N

time = datetime.datetime.now()
time_title = str(time).replace(":",".")
output = str(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}')
#output = str(f'D:/Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}')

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

if Velocity_modes == 1 or Velocity_snaps == 1:

    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    dmd.fit(snapshots_v)
    print()
    os.mkdir(output)

    E = np.linalg.norm(snapshots_v-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_v, 'fro')
    print(E)
    E_30 = np.linalg.norm(snapshots_v[:, 150:151]-dmd.reconstructed_data.real[:, 150:151], 'fro')/np.linalg.norm(snapshots_v[:, 150:151], 'fro')
    E_150 = np.linalg.norm(snapshots_v[:, 950:951]-dmd.reconstructed_data.real[:, 950:951], 'fro')/np.linalg.norm(snapshots_v[:, 950:951], 'fro')

    with open(f'{output}/Velocity_error.txt', 'w') as error:
        general_error = str(E)
        error_100 = str(E_30)
        error_250 = str(E_150)
        error.write('General error: ' + general_error + '\n')
        error.write('t=30.0s: ' + error_100 + '\n')
        error.write('t=150.0s: ' + error_250 + '\n')


    if Velocity_modes == 1:
        print('DMD modes matrix shape:')
        print(dmd.modes.shape)
        num_modes=dmd.modes.shape[1]
        
        mode = np.zeros((nodes, 3))
        print("mode.shape: ", mode.shape)

        for n in range(0, num_modes):
            print(f'Writing dynamic mode number {n}')
            mode[:, 0] = dmd.modes.real[0:nodes, n]
            mode[:, 1] = dmd.modes.real[nodes:2*nodes, n]
            mode[:, 2] = dmd.modes.real[2*nodes:3*nodes, n]
            mesh_velocity.point_data['velocity'] = mode
            mesh_velocity.write(f'{output}/Mode_{n}.vtk')
        print()

    if Velocity_snaps == 1:
        print('DMD reconstruction matrix shape:')
        print(dmd.reconstructed_data.real.T.shape)

        step = np.zeros((nodes, 3))
        print("step.shape: ", step.shape)

        for t in range(0, tf-ti, 50):
            print(f'Writing dmd timestep number {t}')
            step[:, 0] = dmd.reconstructed_data.real[0:nodes, t]
            step[:, 1] = dmd.reconstructed_data.real[nodes:2*nodes, t]
            step[:, 2] = dmd.reconstructed_data.real[2*nodes:3*nodes, t]
            mesh_velocity.point_data['velocity'] = step
            mesh_velocity.write(f'{output}/DMD_timestep_{t}.vtk')
            print('ok')
        print()

    with open(f'{output}/Velocity_eigs.txt', 'w') as eigs_p:
        eigs_txt = str(dmd.eigs.real)
        eigs_p.write(eigs_txt)
    
    if eigenvals_plot == 1:
        for eig in dmd.eigs:
            print(
                "Eigenvalue {}: distance from unit circle {}".format(
                    eig, np.abs(np.sqrt(eig.imag**2 + eig.real**2) - 1)
                )
            )
        plot_eigs(dmd, show_axes=True, show_unit_circle=True)
        print()
           
    if svdvals_plot == 1:
        plt.plot(scipy.linalg.svdvals(np.array([snapshot.flatten() for snapshot in snapshots_v]).T), color="blue")
        plt.yscale("log")
        plt.title('Singular values - Velocity')
        plt.xlabel(r'$\kappa$')
        plt.ylabel(r'$\sigma_\kappa$')
        plt.savefig(f'{output}/Singular values - Velocity')
        plt.close()

