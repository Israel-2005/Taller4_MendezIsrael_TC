clc, clear, close all;

R = 100; 
L = 0.1; 
Cap = 1e-6;

A = [0 1;-1/(L*Cap) -R/L];
B = [0; 1/L];
C = [1/Cap 0;
    0 1];
D = [0; 0];

% Voltaje 

sys = ss(A,B,C(1, :),D(1));
subplot(2,1,1);
step(sys);
xlabel('Time [s]'); ylabel('Vc [V]');
subplot(2,1,2);
impulse(sys);
xlabel('Time [s]'); ylabel('Vc [V]');

% Corriente

sys2 = ss(A, B, C(2, :), D(1));
subplot(2,1,1);
step(sys2);
xlabel('Time [s]'); ylabel('i [t]');
subplot(2,1,2);
impulse(sys2);
xlabel('Time [s]'); ylabel('i [t]');


%% Función de transferencia 

% Voltaje 

[num, den] = ss2tf(A, B, C(1, :), D(1));
tf1 = tf(num(1,:), den);
figure
step(tf1);


% Corriente 


[num, den] = ss2tf(A, B, C(2, :), D(2));
tf2 = tf(num(1,:), den);
figure
step(tf2);






