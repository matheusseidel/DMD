# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
DMD - Generates the error for each node in the domain (map error) - EdgeCFD Data
Considers only pressure
'''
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

ti = 100                 # Initial timestep read
tf = 1195                # Final timestep read
par_svd = 200            # SVD rank
par_tlsq = 200           # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)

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

dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
dmd.fit(snapshots_p)
print()

print('DMD reconstruction matrix shape:')
print(dmd.reconstructed_data.real.shape)
print()


error_raw = np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1, keepdims=True) / \
            np.linalg.norm(snapshots_p, axis=1, keepdims=True)
error = np.nan_to_num(error_raw.flatten(), nan=0.0)


mesh_pressure.point_data['pressure'] = error
mesh_pressure.write(f'Error_point-p_3D.vtk')

print('Erros tratados (NaN -> 0.0):')
print(error)
'''
























# ----------------------------------------------------------- #

from pydmd import DMD
import meshio
import os
import numpy as np
import datetime

time = datetime.datetime.now()
time_title = str(time).replace(":", ".")

# ------------------- Parameter inputs ---------------------- #

ti = 100                    # Initial timestep read
tf = 1195                   # Final timestep read
par_svd = 200               # SVD rank
par_tlsq = 200              # TLSQ rank
par_exact = True            # Exact (boolean)
par_opt = True              # Opt (boolean)
norm_threshold = 1e-10      # Threshold for zero-norm avoidance
error_flag = 1.0            # Value for NaN/inf (flag poor nodes)

# ----------------- Reading pressure data ------------------- #

print("Reading base mesh...")
mesh_pressure = meshio.read('C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk/Data_0.vtk')
pressure = mesh_pressure.point_data['pressure']
print('Pressure data shape: ', pressure.shape)

num_nodes = pressure.shape[0]
num_time_steps = tf - ti
snapshots_p = np.zeros((num_nodes, num_time_steps))

current_t = 0
for t in range(ti, tf):
    mesh_pressure_t = meshio.read(f'C:/Users/mathe/OneDrive/Doutorado/1_Data/EdgeCFD_Loboc_Cilindro_3D/Cilindro_vtk/Data_{t}.vtk')
    snapshots = mesh_pressure_t.point_data['pressure']
    print(f'Reading time step number {t}')
    snapshots_p[:, current_t] = snapshots[:, 0]
    current_t += 1

print(f'{snapshots_p.shape[1]} pressure snapshots were read')
print()

# ---------------------- Pressure DMD ----------------------- #

print("Fitting DMD...")
dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
dmd.fit(snapshots_p)

print('DMD reconstruction shape:', dmd.reconstructed_data.real.shape)
print()


'''
# ------------------- Fixed Error Map Calculation ---------- #

# L2 norms ao longo do tempo (axis=1)
norm_orig = np.linalg.norm(snapshots_p, axis=1, keepdims=True)
norm_diff = np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1, keepdims=True)

# Divisão robusta: onde norm_orig > threshold, else NaN
error = np.divide(norm_diff, norm_orig, 
                  out=np.full_like(norm_orig, np.nan), 
                  where=norm_orig > norm_threshold)

# Trata NaN/Inf: flag como 1.0 (poor prediction)
error = np.nan_to_num(error, nan=error_flag, posinf=error_flag)

# Flatten para VTK point_data (n_nodes,)
error_flat = error.flatten()

# Estatísticas
print(f"Error stats:")
print(f"  Mean: {np.mean(error_flat):.4f}")
print(f"  Median: {np.median(error_flat):.4f}")
print(f"  Max: {np.max(error_flat):.4f}")
print(f"  Frac >0.2: {np.mean(error_flat > 0.2):.1%}")
print(f"  Frac flagged (=={error_flag}): {np.mean(np.abs(error_flat - error_flag) < 1e-10):.1%}")
print(f"  Global Frobenius: {np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, 'fro') / np.linalg.norm(snapshots_p, 'fro'):.4f}")

# Salva VTK
output_dir = f'C:/Users/mathe/OneDrive/Doutorado/2_Codes/DMD'
os.makedirs(output_dir, exist_ok=True)

mesh_pressure.point_data['error_rel'] = error_flat  # Nome descritivo
mesh_pressure.write(f'{output_dir}/Error_point-p_fixed1.vtk')

print(f"Error map saved: {output_dir}/Error_point-p_fixed1.vtk")
print("Done!")
'''



# ------------------- Adaptive Error Map (FINAL FIX) ------- #

norm_orig = np.linalg.norm(snapshots_p, axis=1, keepdims=True)
norm_diff = np.linalg.norm(snapshots_p - dmd.reconstructed_data.real, axis=1, keepdims=True)

# Threshold adaptativo: 1% da mediana (captura ~90% nós fracos)
median_norm = np.median(norm_orig)
norm_threshold = 0.01 * median_norm
print(f"Median norm_orig: {median_norm:.2e}, threshold: {norm_threshold:.2e}")

error = np.divide(norm_diff, norm_orig, 
                  out=np.full_like(norm_orig, np.nan), 
                  where=norm_orig > norm_threshold)

# Clip extremo + flag NaN
error = np.nan_to_num(error, nan=2.0, posinf=2.0)  # 2.0 = "ruim"
error = np.clip(error, 0.0, 1.0)  # Máx 1.0 para cor

error_flat = error.flatten()

# Stats detalhadas
frac_low_norm = np.mean(norm_orig.flatten() <= norm_threshold)
print(f"Frac low-norm flagged: {frac_low_norm:.1%}")
print(f"Error stats (clipped): mean={np.mean(error_flat):.3f}, median={np.median(error_flat):.3f}")

# Salva com threshold info
output_dir = f'C:/Users/mathe/OneDrive/Doutorado/2_Codes/DMD'
os.makedirs(output_dir, exist_ok=True)
mesh_pressure.point_data['error_rel_clipped'] = error_flat
mesh_pressure.point_data['norm_orig'] = norm_orig.flatten()  # Extra: visualize norms!
mesh_pressure.write(f'{output_dir}/Error_adaptive2.vtk')

print(f"Saved: {output_dir}/Error_adaptive2.vtk (com norm_orig)")
print("Visualize 'error_rel_clipped' (azul=preciso), 'norm_orig' (onde fraco=problema)")


