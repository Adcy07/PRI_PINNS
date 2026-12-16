
from pinns_creation.PINNS_Reynolds_H_Xb_entrainable import Pinns_Reynolds
from package._1D_Reynolds._1D_Reynolds_diff_finie import solve_iterative

import functools
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from torch import nn

#SEED TO ENSURE ITS REPRODUCTIBLE
torch.manual_seed(0)

#IF THE COMPUTER HAS A GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#PATH FOR PLOTS
dossier = Path("outputs/graphs")

#HYPERPARAMETERS
n_hidden_layers = 3
loss_regularisation_weight = 0
loss_differential_equation_weight = 20
loss_boundary_weight =  10
loss_P_weight = 0 #Si l'activation de sortie impose P>0, pas besoin
loss_xb_weight = 30
n_nodes_per_layer = 30
activation_hidden = nn.Tanh()
activation_output = nn.Identity() #si on a Softplus, alors on assure P>0 en sortie, plus besoin de loss sur le critère P<0

#TRAINING PARAMETERS
epochs = 2000
lr = 1e-3

#LOSS FUNCTIONS

#on créer la régularisation, on fait la somme des carré des paramètres du modèle
def loss_regularisation_function(model: nn.Module):
    reg = torch.zeros((), device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        if "weight" in name:                      # on régularise les poids, pas les biais
            reg = reg + torch.sum(p.pow(2))
    return reg


def H_function(model,X): #the fluid's height (adimensionalised)
    global H0 
    H = H0 + (X**2)/2

    return H

def loss_negative_pressure(model, X):
    loss = torch.zeros((), device=DEVICE)

    P = model(X)[:,0]
    negative_index = P<0

    if len(P[negative_index]):

        loss += torch.mean(P[negative_index])**2

    return loss


def physics_loss_function_cooling_1D(model, X):
    P = model(X)

    H = H_function(model,X)
    dP_dX = torch.autograd.grad(P, X, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    left_hand_side = torch.autograd.grad(dP_dX*H**3, X, grad_outputs=torch.ones_like(dP_dX*H**3), create_graph=True)[0]
    righ_hand_side  = torch.autograd.grad(H, X, grad_outputs=torch.ones_like(H), create_graph=True)[0]
    residual  = left_hand_side- righ_hand_side

    return torch.mean(residual**2)/len(X)

def boundary_condition_loss_function(model, boundary_conditions, boundary_conditions_first_derivative):
    loss = torch.zeros((), device=DEVICE)

    # Conditions sur p
    x_bc, p_bc = boundary_conditions
    if len(x_bc) > 0:
        x_bc = torch.as_tensor(x_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        p_bc = torch.as_tensor(p_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        loss = loss + torch.mean((model(x_bc) - p_bc) ** 2)

    # Conditions sur dp/dx
    x_d, dp_bc = boundary_conditions_first_derivative
    if len(x_d) > 0:
        x_d = torch.as_tensor(x_d, dtype=torch.float32, device=DEVICE).reshape(-1, 1).requires_grad_(True)
        dp_bc = torch.as_tensor(dp_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        p_d = model(x_d)
        dp_dx = torch.autograd.grad(p_d, x_d, grad_outputs=torch.ones_like(p_d), create_graph=True)[0]
        loss = loss + torch.mean((dp_dx - dp_bc) ** 2)

    return loss

def boundary_condition_loss_function_xb(model):

    loss = torch.zeros((), device=DEVICE)
    X = model.Xb.reshape(1, 1) 
    P_xb = model(X)
    loss += torch.mean(P_xb**2-0)

    dP_dx_xb = torch.autograd.grad(P_xb,X, grad_outputs=torch.ones_like(P_xb), create_graph=True)[0] #observation, pas vérité générale, attention pas utilisable en 2D car dp/dx pas nul à cette frontière de cavitation, La frontière est pas pour x = cst
    loss += torch.mean(dP_dx_xb**2-0)
    return loss

#def analytical_solution_1D()


loss_residual = physics_loss_function_cooling_1D
loss_regularisation = loss_regularisation_function 
loss_boundary = boundary_condition_loss_function
loss_P_penalization_function = loss_negative_pressure
loss_xb = boundary_condition_loss_function_xb

#NETWORK CREATION
#NETWORK CREATION
pinn = Pinns_Reynolds(input_dim=1,output_dim=1,
                          n_hidden_layers=n_hidden_layers,
                          loss_residual_DE=loss_residual,
                          loss_regularisation= loss_regularisation,
                          loss_regularisation_weight=loss_regularisation_weight,
                          loss_residual_DE_weight=loss_differential_equation_weight,
                          loss_boundary_weight= loss_boundary_weight,
                          n_nodes_per_layer=n_nodes_per_layer,
                          epochs=epochs,
                          lr= lr,
                          loss_boundary = loss_boundary,
                          activation_hidden_layer=activation_hidden,
                          activation_output= activation_output,
                          loss_P_penalization = loss_P_penalization_function,
                          loss_P_weight = loss_P_weight,
                          loss_Xb_function= loss_xb,
                          loss_Xb_weight = loss_xb_weight

                          )


#EQUATION SOLUTION 


# CONSTANTS 
Xa = -5
Xb  = 2
H0 = 1

#BOUNDARY CONDITIONS
X_bound = np.array([Xa]) 
P_bound = np.array([0]) 
boundary_conditions = X_bound,P_bound

X_bound_deriv = np.array([])#normalisation, ici inutile car en 0
P_bound_deriv = np.array([]) #normalisation
boundary_conditions_derivatives = X_bound_deriv,P_bound_deriv


#COLLOCATION POINTS
#rajouter seed 

n_collocation_points = 50
X_collocation = (Xa+(Xb-Xa)*torch.rand(n_collocation_points)).view(-1,1).requires_grad_(True).to(DEVICE)

#VISUALIZATION
visualization = np.linspace(Xa,Xb,100)

#TRAINING AND COMPUTING THE LOSS
if __name__ == "__main__": #on fait l'entrainement que si on le veut vraiment
    losses = pinn.fit(boundary_conditions,boundary_conditions_derivatives,X_collocation,visualization) 

#SAUVEGARDE DES POIDS DU MODELE
PATH = "current_best_model"
torch.save(pinn.state_dict(), PATH)


x = np.linspace(Xa, Xb, 100)
H0 = 1
P_diff = solve_iterative(x, H0) 


#INFERENCE

P_net = pinn.predict(x)    # entrée normalisée
print(f"Xb = {pinn.Xb.item()}")

#Résolution différence finie


#FIGURE FOR INFERENCE RESULT
plt.figure()

plt.plot(x, P_net,label = "Network prediction ")
plt.plot(x,P_diff,label = "Finite differences")

plt.legend()
plt.ylabel('Pressure')
plt.xlabel('X')
file_name = f"OUTPUT_{str(activation_hidden)}_{n_hidden_layers}hidden_{n_nodes_per_layer}n_nodes_per_layer_{loss_regularisation_weight}regu_{loss_differential_equation_weight}residual_{loss_boundary_weight}boudary_{loss_P_weight}loss_P_weight_{epochs}epoch_{lr}lr_{n_collocation_points}collocation.png"
plt.savefig(file_name)



