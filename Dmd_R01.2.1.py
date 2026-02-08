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
Considers only pressure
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
import datetime

time = datetime.datetime.now()
time_title = str(time).replace(":",".")

# ------------------- Parameter inputs ---------------------- #

ti = 100                # Initial timestep read
tf = 1100               # Final timestep read; max = 1335
par_svd = 200           # SVD rank
par_tlsq = 200          # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
Pressure_modes = 1      # Run pressure dmd modes? 1 = Y, 0 = N
Pressure_snaps = 1      # Run pressure dmd reconstruction? 1 = Y, 0 = N
svdvals_plot = 1        # Plot singular values? 1 = Y, 0 = N
eigenvals_plot = 1      # Save eigenvalues plt? 1 = Y, 0 = N

# Erros robustos com tratamento de norma zero/NaN

def safe_relative_error(original, recon):
    residuo_norm = np.linalg.norm(original - recon, 'fro')
    orig_norm = np.linalg.norm(original, 'fro')
    if orig_norm == 0:
        return 0.0  # Perfeito se original constante
    return residuo_norm / orig_norm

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

if Pressure_modes == 1 or Pressure_snaps == 1:

    dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
    dmd.fit(snapshots_p)
    print()
    os.mkdir(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}')

    E = safe_relative_error(snapshots_p, dmd.reconstructed_data.real)
    E_30 = safe_relative_error(snapshots_p[:, 150:151], dmd.reconstructed_data.real[:, 150:151])
    E_150 = safe_relative_error(snapshots_p[:, 950:951], dmd.reconstructed_data.real[:, 950:951])

    #E = np.linalg.norm(snapshots_p-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_p, 'fro')
    #print(E)
    #E_30 = np.linalg.norm(snapshots_p[:, 150:151]-dmd.reconstructed_data.real[:, 150:151], 'fro')/np.linalg.norm(snapshots_p[:, 150:151], 'fro')
    #E_150 = np.linalg.norm(snapshots_p[:, 950:951]-dmd.reconstructed_data.real[:, 950:951], 'fro')/np.linalg.norm(snapshots_p[:, 950:951], 'fro')

    with open(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}/Pressure_error.txt', 'w') as error:
        general_error = str(E)
        error_100 = str(E_30)
        error_250 = str(E_150)
        error.write('General error: ' + general_error + '\n')
        error.write('t=30.0s: ' + error_100 + '\n')
        error.write('t=150.0s: ' + error_250 + '\n')


    if Pressure_modes == 1:
        print('DMD modes matrix shape:')
        print(dmd.modes.shape)
        num_modes=dmd.modes.shape[1]
        
        for n in range(0, num_modes):
            print(f'Writing dynamic mode number {n}')
            mode = dmd.modes.real[:, n]
            mesh_pressure.point_data['pressure'] = mode
            mesh_pressure.write(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}/Mode_{n}.vtk')
        print()

    if Pressure_snaps == 1:
        print('DMD reconstruction matrix shape:')
        print(dmd.reconstructed_data.real.T.shape)

        for t in range(0, tf-ti, 10):
            print(f'Writing dmd timestep number {t}')
            step = dmd.reconstructed_data.real[:, t]
            mesh_pressure.point_data['pressure'] = step
            mesh_pressure.write(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}/DMD_timestep_{t}.vtk')
        print()

    with open(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}/Pressure_eigs.txt', 'w') as eigs_p:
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
        plt.plot(scipy.linalg.svdvals(np.array([snapshot.flatten() for snapshot in snapshots_p]).T), color="blue")
        plt.yscale("log")
        plt.title('Singular values - Pressure')
        plt.xlabel(r'$\kappa$')
        plt.ylabel(r'$\sigma_\kappa$')
        plt.savefig(f'C:/Users/mathe/OneDrive/Doutorado/3_Outputs/DMD/EdgeCFD_Loboc_Cilindro_3D/Dmd - P_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{time_title[0:19]}/Singular values - Pressure')