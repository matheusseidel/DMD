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
Considers only velocity - Runs one independent DMD for each component
There is a parameter dedicated to the output path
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
Velocity_snaps = 1      # Run velocity dmd reconstruction? 1 = Y, 0 = N
svdvals_plot = 1        # Plot singular values? 1 = Y, 0 = N
eigenvals_plot = 0      # Save eigenvalues plt? 1 = Y, 0 = N

time = datetime.datetime.now()
time_title = str(time).replace(":",".")
output = str(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}')

# ----------------- Reading velocity v1 data ------------------- #

current_t = 0 

mesh_velocity = meshio.read('C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_0.vtk')
velocity = mesh_velocity.point_data['velocity']
print('Velocity data shape: ', velocity.shape)

num_nodes = velocity.shape[0]
num_time_steps = tf - ti

snapshots_v1 = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    mesh_velocity_t = meshio.read(f'C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_{t}.vtk')
    snapshots = mesh_velocity_t.point_data['velocity']
    print(f'Reading time step number {t}')
    snapshots_v1[:, current_t] = snapshots[:, 0]
    current_t = current_t + 1

print(f'{snapshots_v1.shape[1]} velocity v1 snapshots were read')
print()

# ---------------------- Velocity v1 DMD ----------------------- #

if Velocity_modes == 1 or Velocity_snaps == 1:

    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    dmd.fit(snapshots_v1)
    print()
    os.mkdir(output)

    E = np.linalg.norm(snapshots_v1-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_v1, 'fro')
    print(E)
    E_30 = np.linalg.norm(snapshots_v1[:, 150:151]-dmd.reconstructed_data.real[:, 150:151], 'fro')/np.linalg.norm(snapshots_v1[:, 150:151], 'fro')
    E_150 = np.linalg.norm(snapshots_v1[:, 950:951]-dmd.reconstructed_data.real[:, 950:951], 'fro')/np.linalg.norm(snapshots_v1[:, 950:951], 'fro')

    with open(f'{output}/Velocity_v1_error.txt', 'w') as error:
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
        
        mode = np.zeros((num_nodes, 3))
        print("mode.shape: ", mode.shape)

        for n in range(0, num_modes):
            print(f'Writing dynamic mode number {n}')
            mode[:, 0] = dmd.modes.real[:, n]
            mesh_velocity.point_data['velocity'] = mode
            mesh_velocity.write(f'{output}/Mode_{n}.vtk')
        print()

    if Velocity_snaps == 1:
        print('DMD reconstruction matrix shape:')
        print(dmd.reconstructed_data.real.T.shape)

        step = np.zeros((num_nodes, 3))
        print("step.shape: ", step.shape)

        for t in range(0, tf-ti):
            print(f'Writing dmd timestep number {t}')
            step[:, 0] = dmd.reconstructed_data.real[:, t]
            mesh_velocity.point_data['velocity'] = step
            mesh_velocity.write(f'{output}/DMD_timestep_{t}.vtk')
        print()

    with open(f'{output}/Velocity_v1_eigs.txt', 'w') as eigs_p:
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
        plt.plot(scipy.linalg.svdvals(np.array([snapshot.flatten() for snapshot in snapshots_v1]).T), color="blue")
        plt.yscale("log")
        plt.title('Singular values - Velocity v1')
        plt.xlabel(r'$\kappa$')
        plt.ylabel(r'$\sigma_\kappa$')
        plt.savefig(f'{output}/Singular values - Velocity v1')
        plt.close()

# -------------------------------------------------------------- #

# ----------------- Reading velocity v2 data ------------------- #

current_t = 0 

mesh_velocity = meshio.read('C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_0.vtk')
velocity = mesh_velocity.point_data['velocity']
print('Velocity data shape: ', velocity.shape)

num_nodes = velocity.shape[0]
num_time_steps = tf - ti

snapshots_v2 = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    mesh_velocity_t = meshio.read(f'C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_{t}.vtk')
    snapshots = mesh_velocity_t.point_data['velocity']
    print(f'Reading time step number {t}')
    snapshots_v2[:, current_t] = snapshots[:, 1]
    current_t = current_t + 1

print(f'{snapshots_v2.shape[1]} velocity v2 snapshots were read')
print()

# ---------------------- Velocity v2 DMD ----------------------- #

if Velocity_modes == 1 or Velocity_snaps == 1:

    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    dmd.fit(snapshots_v2)
    print()

    E = np.linalg.norm(snapshots_v2-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_v2, 'fro')
    print(E)
    E_30 = np.linalg.norm(snapshots_v2[:, 150:151]-dmd.reconstructed_data.real[:, 150:151], 'fro')/np.linalg.norm(snapshots_v2[:, 150:151], 'fro')
    E_150 = np.linalg.norm(snapshots_v2[:, 950:951]-dmd.reconstructed_data.real[:, 950:951], 'fro')/np.linalg.norm(snapshots_v2[:, 950:951], 'fro')

    with open(f'{output}/Velocity_v2_error.txt', 'w') as error:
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
        
        mode = np.zeros((num_nodes, 3))
        print("mode.shape: ", mode.shape)

        for n in range(0, num_modes):
            print(f'Writing dynamic mode number {n}')
            mode[:, 1] = dmd.modes.real[:, n]
            mesh = meshio.read(f'{output}/Mode_{n}.vtk')
            data = mesh.point_data['velocity']
            data[:, 1] = mode[:, 1]
            mesh.point_data['velocity'] = data
            mesh.write(f'{output}/Mode_{n}.vtk')
        print()

    if Velocity_snaps == 1:
        print('DMD reconstruction matrix shape:')
        print(dmd.reconstructed_data.real.T.shape)

        step = np.zeros((num_nodes, 3))
        print("step.shape: ", step.shape)

        for t in range(0, tf-ti):
            print(f'Writing dmd timestep number {t}')
            step[:, 1] = dmd.reconstructed_data.real[:, t]
            mesh = meshio.read(f'{output}/DMD_timestep_{t}.vtk')
            data = mesh.point_data['velocity']
            data[:, 1] = step[:, 1]
            mesh.point_data['velocity'] = data
            mesh.write(f'{output}/DMD_timestep_{t}.vtk')
        print()

    with open(f'{output}/Velocity_v2_eigs.txt', 'w') as eigs_p:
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
        plt.plot(scipy.linalg.svdvals(np.array([snapshot.flatten() for snapshot in snapshots_v2]).T), color="blue")
        plt.yscale("log")
        plt.title('Singular values - Velocity v2')
        plt.xlabel(r'$\kappa$')
        plt.ylabel(r'$\sigma_\kappa$')
        plt.savefig(f'{output}/Singular values - Velocity v2')
        plt.close()

# -------------------------------------------------------------- #

# ----------------- Reading velocity v3 data ------------------- #

current_t = 0 

mesh_velocity = meshio.read('C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_0.vtk')
velocity = mesh_velocity.point_data['velocity']
print('Velocity data shape: ', velocity.shape)

num_nodes = velocity.shape[0]
num_time_steps = tf - ti

snapshots_v3 = np.zeros((num_nodes, num_time_steps))

for t in range(ti, tf):
    mesh_velocity_t = meshio.read(f'C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk_velocity/Data_{t}.vtk')
    snapshots = mesh_velocity_t.point_data['velocity']
    print(f'Reading time step number {t}')
    snapshots_v3[:, current_t] = snapshots[:, 2]
    current_t = current_t + 1

print(f'{snapshots_v3.shape[1]} velocity v3 snapshots were read')
print()

# ---------------------- Velocity v3 DMD ----------------------- #

if Velocity_modes == 1 or Velocity_snaps == 1:

    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    dmd.fit(snapshots_v3)
    print()

    E = np.linalg.norm(snapshots_v3-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_v3, 'fro')
    print(E)
    E_30 = np.linalg.norm(snapshots_v3[:, 150:151]-dmd.reconstructed_data.real[:, 150:151], 'fro')/np.linalg.norm(snapshots_v3[:, 150:151], 'fro')
    E_150 = np.linalg.norm(snapshots_v3[:, 950:951]-dmd.reconstructed_data.real[:, 950:951], 'fro')/np.linalg.norm(snapshots_v3[:, 950:951], 'fro')

    with open(f'{output}/Velocity_v3_error.txt', 'w') as error:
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
        
        mode = np.zeros((num_nodes, 3))
        print("mode.shape: ", mode.shape)

        for n in range(0, num_modes):
            print(f'Writing dynamic mode number {n}')
            mode[:, 2] = dmd.modes.real[:, n]
            mesh = meshio.read(f'{output}/Mode_{n}.vtk')
            data = mesh.point_data['velocity']
            data[:, 2] = mode[:, 2]
            mesh.point_data['velocity'] = data
            mesh.write(f'{output}/Mode_{n}.vtk')
        print()

    if Velocity_snaps == 1:
        print('DMD reconstruction matrix shape:')
        print(dmd.reconstructed_data.real.T.shape)

        step = np.zeros((num_nodes, 3))
        print("step.shape: ", step.shape)

        for t in range(0, tf-ti):
            print(f'Writing dmd timestep number {t}')
            step[:, 2] = dmd.reconstructed_data.real[:, t]
            mesh = meshio.read(f'{output}/DMD_timestep_{t}.vtk')
            data = mesh.point_data['velocity']
            data[:, 2] = step[:, 2]
            mesh.point_data['velocity'] = data
            mesh.write(f'{output}/DMD_timestep_{t}.vtk')
        print()

    with open(f'{output}/Velocity_v3_eigs.txt', 'w') as eigs_p:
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
        plt.plot(scipy.linalg.svdvals(np.array([snapshot.flatten() for snapshot in snapshots_v3]).T), color="blue")
        plt.yscale("log")
        plt.title('Singular values - Velocity v3')
        plt.xlabel(r'$\kappa$')
        plt.ylabel(r'$\sigma_\kappa$')
        plt.savefig(f'{output}/Singular values - Velocity v3')
        plt.close()
