
from pinns_creation.PINNS_Reynolds_H_fully_floaded import Pinns_Reynolds
from package._1D_Reynolds._1D_Reynolds_diff_finie import solve_iterative
from package._1D_Reynolds.analytical_solution_1D import analytical_solution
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
n_nodes_per_layer = 25
activation_hidden = nn.Tanh()


#TRAINING PARAMETERS
epochs = 12000
lr = 1e-2
alpha = 0.2 #alpha = 0 keep only the contribution of the new, alpha = 1 keep old contribution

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
    P = model(X)[:, 0]
    return torch.mean(torch.relu(-P)**2) #On garde que les parties négatives


def physics_loss_function(model, X):
    P = model(X)

    H = H_function(model,X)
    dP_dX = torch.autograd.grad(P, X, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    left_hand_side = torch.autograd.grad(dP_dX*H**3, X, grad_outputs=torch.ones_like(dP_dX*H**3), create_graph=True)[0]
    righ_hand_side  = torch.autograd.grad(H, X, grad_outputs=torch.ones_like(H), create_graph=True)[0]
    residual  = left_hand_side- righ_hand_side

    return torch.mean(residual**2)

def boundary_condition_loss_function(model, boundary_conditions, boundary_conditions_first_derivative):
    loss = torch.zeros((), device=DEVICE)

    # Conditions sur p
    x_bc, p_bc = boundary_conditions
    if len(x_bc) > 0:
        x_bc = torch.as_tensor(x_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        p_bc = torch.as_tensor(p_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        loss = loss + torch.mean((model(x_bc) - p_bc) ** 2)

    return loss

#def analytical_solution_1D()


loss_residual = physics_loss_function
loss_regularisation = loss_regularisation_function 
loss_boundary = boundary_condition_loss_function
loss_P_penalization_function = loss_negative_pressure

#NETWORK CREATION
#NETWORK CREATION
pinn = Pinns_Reynolds(input_dim=1,output_dim=1,
                          n_hidden_layers=n_hidden_layers,
                          loss_residual_DE=loss_residual,
                          n_nodes_per_layer=n_nodes_per_layer,
                          epochs=epochs,
                          lr= lr,
                          loss_boundary = loss_boundary,
                          activation_hidden_layer=activation_hidden,
                          loss_P = loss_P_penalization_function,
                          alpha = alpha
                          )


#EQUATION SOLUTION 


# CONSTANTS 
Hb = 1.226 #issue d'une résolution newton raphson pour xa = -infini
Xa = -20
Xb  = np.sqrt(2*(Hb-1))

H0 = 1

#BOUNDARY CONDITIONS
X_bound = np.array([Xa,Xb]) 
P_bound = np.array([0,0]) 
boundary_conditions = X_bound,P_bound

X_bound_deriv = np.array([])#normalisation, ici inutile car en 0
P_bound_deriv = np.array([]) #normalisation
boundary_conditions_derivatives = X_bound_deriv,P_bound_deriv


#COLLOCATION POINTS
#rajouter seed 

densite_collocation = 10 #en point par unité d'abcisse X 
n_collocation_points = int((Xb-Xa)*densite_collocation)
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

#INFERENCE

P_net = pinn.predict(x)    # entrée normalisée

#ANALYTICAL SOLUTION


P_analytical = analytical_solution(x,Hb)

#FIGURE FOR INFERENCE RESULT
plt.figure()

plt.plot(x, P_net,label = "Network prediction ")
plt.plot(x,P_analytical, label = "Analytical")

plt.legend()
plt.ylabel('Pressure')
plt.xlabel('X')
file_name = f"OUTPUT_{str(activation_hidden)}_{n_hidden_layers}hidden_{n_nodes_per_layer}n_nodes_per_layer_{epochs}epoch_{lr}lr_{n_collocation_points}collocation.png"
plt.savefig(file_name)



