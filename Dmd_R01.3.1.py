# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
Basic DMD - Artem's Wind Turbine Data
Runs DMD, saves modes and snaps
Calculates error for [0, tf]
Plots eigenvalues
Considers the selected parameter
Code for local run
'''

# ----------------------------------------------------------- #

from pydmd import DMD
#import h5py
import meshio
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy
from pydmd.plotter import plot_eigs
import time
import datetime

start_time = time.time()

# ------------------- Parameter inputs ---------------------- #

ti = 50000              # Initial timestep read
tf = ti + 50            # Final timestep read; max = 1335
t_step = 1
par_svd = 200           # SVD rank
par_tlsq = 200          # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
Pressure_modes = 1      # Run pressure dmd modes? 1 = Y, 0 = N
Pressure_snaps = 0      # Run pressure dmd reconstruction? 1 = Y, 0 = N
svdvals_plot = 1        # Plot singular values? 1 = Y, 0 = N
eigenvals_plot = 1      # Save eigenvalues plt? 1 = Y, 0 = N

# ----------------- Reading pressure data ------------------- #

mesh_pressure = meshio.read('C:/Data/vtk_solution.vtk')
pressure = mesh_pressure.point_data['P']
print('Pressure data shape: ', pressure.shape)


file_path = 'C:/Data/' # Diretório relativo onde estão os snapshots
field_to_be_read = "P" # "U", "V", "W", "PHI", "P"
filenames_vtk = 'C:/Data/'

filenames = [file_path + "solution.0." + str(i) + ".tec" for i in range(ti, tf+1, t_step)]
print(filenames)
print()
print()

def store_snapshots(snapshot, i, filenames, snapshots_p=None):
    """ 
    Função que cria a matriz de snapshots e/ou salva cada snapshot.
    """
    if not isinstance(snapshots_p, (np.ndarray, np.generic)):
        snapshots_p = np.zeros((snapshot["P"].shape[0], len(filenames)))
    snapshots_p[:, i] = snapshot["P"]
    return snapshots_p

def store_vtk_snapshots(filenames_vtk, i, mesh):
    """
    Função que salva os arquivos em VTK caso seja necessário.
    """
    meshio.write(filenames_vtk[i], mesh)

GENERATE_SNAPSHOTS = True # Flag para ativar geração da matriz de snapshots
EXPORT_VTK = False # Flag para ativar o salvamento dos snapshots em VTK

snapshots_p = None

# Comentado caso surja a necessidade de salvar os snapshots em outro diretório
# if EXPORT_VTK:
#     dir = 'uniform_inflow_files_vtk'
#     if os.path.exists(dir):
#         shutil.rmtree(dir)
#     os.makedirs(dir)
#     filenames_vtk = [filename[:-4].replace(".", "_") + ".vtk" for filename in filenames]

for i, filename in enumerate(filenames): # Loop nos filenames
    print(i, filename)
    mesh = meshio.read(filename) # Leitura dos snapshots

    point_data = mesh.point_data  # Dicionário contendo os snapshots

    snapshots_p = store_snapshots(point_data, i, filenames, snapshots_p) if GENERATE_SNAPSHOTS else None # Stackar snapshots dependendo da flag
    #store_vtk_snapshots(filenames_vtk, i, mesh) # Salvar VTK dependendo da flag

np.save("snapshots.npy", snapshots_p) if GENERATE_SNAPSHOTS else None # Salvar snapshots em binário numpy se necessário

print()
print()
print()

end_time = time.time()

elapsed_time = end_time - start_time
print("Elapsed time: ", elapsed_time) 

print(snapshots_p)
print(type(snapshots_p))
print(snapshots_p.shape)



# ---------------------- Pressure DMD ----------------------- #

dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
dmd.fit(snapshots_p)
print()
time = datetime.datetime.now()
time_title = str(time).replace(":",".")
os.mkdir(f'C:/Data/{time_title[0:19]}')

E = np.linalg.norm(snapshots_p-dmd.reconstructed_data.real, 'fro')/np.linalg.norm(snapshots_p, 'fro')
print(E)


with open(f'C:/Data/{time_title[0:19]}/Pressure_error.txt', 'w') as error:
    general_error = str(E)
    error.write('General error: ' + general_error + '\n')   

if Pressure_modes == 1:
    print('DMD modes snapshots_p shape:')
    print(dmd.modes.shape)
    num_modes=dmd.modes.shape[1]
    
    for n in range(0, num_modes):
        print(f'Writing dynamic mode number {n}')
        mode = dmd.modes.real[:, n]
        mesh_pressure.point_data['P'] = mode
        mesh_pressure.write(f'C:/Data/{time_title[0:19]}/Mode_{n}.vtk')
    print()
    
if Pressure_snaps == 1:
    print('DMD reconstruction snapshots_p shape:')
    print(dmd.reconstructed_data.real.T.shape)

    for t in range(0, tf-ti, 1):
        print(f'Writing dmd timestep number {t}')
        step = dmd.reconstructed_data.real[:, t]
        mesh_pressure.point_data['P'] = step
        mesh_pressure.write(f'C:/Data/{time_title[0:19]}/DMD_timestep_{t}.vtk')
    print()

with open(f'C:/Data/{time_title[0:19]}/Pressure_eigs.txt', 'w') as eigs_p:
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
           
    