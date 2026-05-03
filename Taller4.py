import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import control as ctrl

R   = 100
L   = 0.1
Cap = 1e-6

# Matrices 
A = np.array([[0,      1/Cap],
              [-1/L,  -R/L]])
B = np.array([[0],
              [1/L]])
C_vc = np.array([[1/Cap, 0]])
C_i  = np.array([[0, 1]])
D    = np.array([[0]])


sys_vc = ctrl.ss(A, B, C_vc, D)
sys_i  = ctrl.ss(A, B, C_i, D)

t_sim = np.linspace(0, 0.015, 5000)

# ── Vc ──
t1, y_step_vc = ctrl.step_response(sys_vc, T=t_sim)
t2, y_imp_vc  = ctrl.impulse_response(sys_vc, T=t_sim)

fig, ax = plt.subplots(2, 1, figsize=(8, 6))
ax[0].plot(t1, y_step_vc.flatten(), 'b', linewidth=1.2)
ax[0].set_title('Step Response')
ax[0].set_xlabel('Time [s]')
ax[0].set_ylabel('Vc [V]')
ax[0].grid(True)

ax[1].plot(t2, y_imp_vc.flatten(), 'b', linewidth=1.2)
ax[1].set_title('Impulse Response')
ax[1].set_xlabel('Time [s]')
ax[1].set_ylabel('Vc [V]')
ax[1].grid(True)
plt.tight_layout()
plt.savefig('python_imagen1.png', dpi=150)
plt.show()
plt.close()

# ── Escalón e impulso para i ──
t3, y_step_i = ctrl.step_response(sys_i, T=t_sim)
t4, y_imp_i  = ctrl.impulse_response(sys_i, T=t_sim)

fig, ax = plt.subplots(2, 1, figsize=(8, 6))
ax[0].plot(t3, y_step_i.flatten(), 'b', linewidth=1.2)
ax[0].set_title('Step Response')
ax[0].set_xlabel('Time [s]')
ax[0].set_ylabel('i [t]')
ax[0].grid(True)

ax[1].plot(t4, y_imp_i.flatten(), 'b', linewidth=1.2)
ax[1].set_title('Impulse Response')
ax[1].set_xlabel('Time [s]')
ax[1].set_ylabel('i [t]')
ax[1].grid(True)
plt.tight_layout()
plt.savefig('python_imagen2.png', dpi=150)
plt.show()
plt.close()

# ── Función de transferencia ──
tf_vc = ctrl.ss2tf(sys_vc)
tf_i  = ctrl.ss2tf(sys_i)

t5, y_tf_vc = ctrl.step_response(tf_vc, T=t_sim)
t6, y_tf_i  = ctrl.step_response(tf_i,  T=t_sim)

plt.figure(figsize=(8, 4))
plt.plot(t5, y_tf_vc.flatten(), 'b', linewidth=1.2)
plt.title('Step Response')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.tight_layout()
plt.savefig('python_imagen3.png', dpi=150)
plt.show()
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(t6, y_tf_i.flatten(), 'b', linewidth=1.2)
plt.title('Step Response')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.tight_layout()
plt.savefig('python_imagen4.png', dpi=150)
plt.show()
plt.close()

# ── RK4 ──
def modelRLC(x, A, B, u):
    return A @ x + B.flatten() * u

h  = 1e-6
ts = 0.015
t_rk = np.arange(0, ts + h, h)
N    = len(t_rk)

X      = np.zeros((N, 2))
X[0,:] = [0, 0]

for k in range(N - 1):
    xk = X[k,:]
    k1 = modelRLC(xk,          A, B, 1)
    k2 = modelRLC(xk + h/2*k1, A, B, 1)
    k3 = modelRLC(xk + h/2*k2, A, B, 1)
    k4 = modelRLC(xk + h*k3,   A, B, 1)
    X[k+1,:] = xk + (h/6)*(k1 + 2*k2 + 2*k3 + k4)

y_vc_rk = (C_vc @ X.T).flatten()
y_i_rk  = (C_i  @ X.T).flatten()

plt.figure(figsize=(8, 4))
plt.plot(t_rk, y_vc_rk, 'b', linewidth=1.2)
plt.title('Respuesta al escalón - Voltaje Capacitor (RK4)')
plt.xlabel('Time [s]')
plt.ylabel('Voltaje Capacitor [V]')
plt.grid(True)
plt.tight_layout()
plt.savefig('python_imagen5.png', dpi=150)
plt.show()
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(t_rk, y_i_rk, 'r', linewidth=1.2)
plt.title('Respuesta al escalón - Corriente (RK4)')
plt.xlabel('Time [s]')
plt.ylabel('Corriente [A]')
plt.grid(True)
plt.tight_layout()
plt.savefig('python_imagen6.png', dpi=150)
plt.show()
plt.close()

# ── Señal arbitraria ──
ts2   = 0.05
t_arb = np.arange(0, ts2 + h, h)
N2    = len(t_arb)
u_arb = np.zeros(N2)
u_arb[(t_arb >= 0.01) & (t_arb < 0.03)] = 1.0
u_arb[t_arb >= 0.03] = 2.0

df = pd.DataFrame({'time': t_arb, 'u': u_arb})
df.to_csv('senal_arbitraria.csv', index=False)

# ── Correr RK4 por tramos ──
df_csv = pd.read_csv('senal_arbitraria.csv')
t_csv  = df_csv['time'].values
u_csv  = df_csv['u'].values
N_csv  = len(t_csv)

X2      = np.zeros((N_csv, 2))
X2[0,:] = [0, 0]

for k in range(N_csv - 1):
    xk  = X2[k,:]
    u_k = u_csv[k]
    k1 = modelRLC(xk,          A, B, u_k)
    k2 = modelRLC(xk + h/2*k1, A, B, u_k)
    k3 = modelRLC(xk + h/2*k2, A, B, u_k)
    k4 = modelRLC(xk + h*k3,   A, B, u_k)
    X2[k+1,:] = xk + (h/6)*(k1 + 2*k2 + 2*k3 + k4)

y_vc_arb = (C_vc @ X2.T).flatten()

plt.figure(figsize=(8, 4))
plt.plot(t_csv*1e3, u_csv, 'r', linewidth=1.5)
plt.title('Señal arbitraria de entrada (desde CSV)')
plt.xlabel('Time [ms]')
plt.ylabel('u [V]')
plt.grid(True)
plt.tight_layout()
plt.savefig('python_imagen7.png', dpi=150)
plt.show()
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(t_csv*1e3, y_vc_arb, 'b', linewidth=1.5)
plt.title('Respuesta Vc - Señal arbitraria desde CSV (RK4)')
plt.xlabel('Time [ms]')
plt.ylabel('Vc [V]')
plt.grid(True)
plt.tight_layout()
plt.savefig('python_imagen8.png', dpi=150)
plt.show()
plt.close()