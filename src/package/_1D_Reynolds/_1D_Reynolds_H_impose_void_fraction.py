
from pinns_creation.PINNS_Reynolds_H_starved import Pinns_Reynolds
from package._1D_Reynolds._1D_Reynolds_diff_finie import solve_iterative
from analytical_solution_1D import analytical_solution
import functools
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from torch import nn

#SEED TO ENSURE ITS REPRODUCTIBLE
torch.manual_seed(2)

#IF THE COMPUTER HAS A GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#PATH FOR PLOTS
dossier = Path("outputs/graphs")

#HYPERPARAMETERS
n_hidden_layers = 3
n_nodes_per_layer = 20
loss_reynolds_weight_init = 1
loss_boundary_weight_init = 1
loss_void_weight_init = 1
activation_hidden = nn.Tanh()


#TRAINING PARAMETERS
epochs = 20000
lr = 1e-3

#FILM THICKNESS FUNCTION

def H_function(X): #the fluid's height (adimensionalised)
    H = H0 + (X**2)/2
    return H

#LOSS FUNCTIONS

def loss_reynolds_equation(model, X, norm):

    output =  model(X,norm)
    P = output[:, 0].unsqueeze(1)   # (N,) -> (N,1)
    Theta = output[:, 1].unsqueeze(1)  
  
    H = H_function(X) #la normalisation n'est pas faite sur celle ci !

    dP_dX = torch.autograd.grad(P, X, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    left_hand_side = torch.autograd.grad(dP_dX*H**3, X, grad_outputs=torch.ones_like(dP_dX*H**3), create_graph=True)[0]
    righ_hand_side  = torch.autograd.grad((1-Theta)*H, X, grad_outputs=torch.ones_like(H*(1-Theta)), create_graph=True)[0]

    residual  = left_hand_side - righ_hand_side

 

    return torch.mean(residual**2)


def loss_void(model, X, norm):

    output = model(X,norm) # evaluate at collocation points

    P = output[:,0].unsqueeze(1)
    Theta = output[:,1].unsqueeze(1)  


    residual_void = P + Theta - torch.sqrt(P**2 + Theta**2 )
    
    return torch.mean(residual_void**2)


def loss_boundary_conditions(model, boundary_conditions,norm):

    loss = torch.zeros((), device=DEVICE)

    x_theta_bc,theta_bc, x_p_bc, p_bc = boundary_conditions

    if len(x_theta_bc) > 0:
        
        x_theta_bc = torch.as_tensor(x_theta_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        theta_bc = torch.as_tensor(theta_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)

        theta_network_bc = model(x_theta_bc,norm)[:,1].unsqueeze(1) 
        
        loss = loss + torch.mean((theta_network_bc - theta_bc) ** 2) 

    if len(x_p_bc)>0:


        x_p_bc = torch.as_tensor(x_p_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        p_bc = torch.as_tensor(p_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        
        p_network_bc = model(x_p_bc,norm)[:,0].unsqueeze(1) 

        
        loss = loss + torch.mean((p_network_bc - p_bc) ** 2) 

    return loss


#NETWORK CREATION
#NETWORK CREATION
pinn = Pinns_Reynolds(input_dim=1,output_dim=2,
                          n_hidden_layers=n_hidden_layers,
                          loss_residual_DE=loss_reynolds_equation,
                          n_nodes_per_layer=n_nodes_per_layer,
                          epochs=epochs,
                          lr= lr,
                          loss_boundary = loss_boundary_conditions,
                          activation_hidden_layer=activation_hidden,
                          loss_void_function= loss_void,
                          loss_residual_DE_weight_init = loss_reynolds_weight_init,
                          loss_boundary_weight_init=loss_boundary_weight_init,
                          loss_void_weight_init = loss_void_weight_init
                          )


#EQUATION SOLUTION 


# CONSTANTS 
X_left = -5
X_right = 5
H0 = 1

H_oil = 1.1
theta_X_left = (H_function(X_left)-H_oil)/ H_function(X_left)
print(theta_X_left)
Hb = H_oil
print(Hb)
Xb_solution_cavitation  = np.sqrt(2*(Hb-1))
print(Xb_solution_cavitation)

#BOUNDARY CONDITIONS
norm = (X_right-X_left)
X_Theta_bound = np.array([X_left]) 
X_P_bound = np.array([X_left, X_right]) 
P_bound = np.array([0,0]) 
Theta_bound = np.array([theta_X_left]) 
boundary_conditions = X_Theta_bound,Theta_bound,X_P_bound,P_bound

#COLLOCATION POINTS

densite_collocation = 20 #en point par unité d'abcisse X 
n_collocation_points = int((X_right-X_left)*densite_collocation)

#VISUALIZATION
visualization = np.linspace(X_left,X_right,100)


#TRAINING AND COMPUTING THE LOSS
losses = pinn.fit(boundary_conditions,densite_collocation,X_left, X_right,visualization) 

#SAUVEGARDE DES POIDS DU MODELE
PATH = "current_best_model"
torch.save(pinn.state_dict(), PATH)


x = np.linspace(X_left,X_right)
x_solution = np.linspace(X_left, Xb_solution_cavitation, 100)




#INFERENCE

results = pinn.predict(x,norm)
P_net = results[:,0]   
theta = results[:,1] 

#ANALYTICAL
P_analytical = analytical_solution(x_solution,Hb)

#FIGURE FOR INFERENCE RESULT
plt.figure()

plt.plot(x, P_net,label = "Network prediction ")
plt.plot(x_solution, np.maximum(P_analytical,np.zeros_like(P_analytical)),label = "Analytical ")
#plt.plot(x,theta,label = " Theta")

plt.legend()
plt.ylabel('Pressure')
plt.xlabel('X')
file_name = f"OUTPUT_{str(activation_hidden)}_{n_hidden_layers}hidden_{n_nodes_per_layer}n_nodes_per_layer_weight{epochs}epoch_{lr}lr_{n_collocation_points}collocation.png"
plt.savefig(file_name)



