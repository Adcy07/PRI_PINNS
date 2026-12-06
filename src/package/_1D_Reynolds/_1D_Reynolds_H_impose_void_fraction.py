
from pinns_creation.PINNS_Reynolds_H_starved import Pinns_Reynolds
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
n_nodes_per_layer = 30
activation_hidden = nn.Tanh()


#TRAINING PARAMETERS
epochs = 10000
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
    P = model(X)[:, 0]
    return torch.mean(torch.relu(-P)**2) #On garde que les parties négatives


def residual_de_function(model, X):
    output =  model(X)
    P = output[:,0]
    Theta = output[:,1]

    H = H_function(model,X)
    dP_dX = torch.autograd.grad(P, X, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    left_hand_side = torch.autograd.grad(dP_dX*H**3, X, grad_outputs=torch.ones_like(dP_dX*H**3), create_graph=True)[0]
    righ_hand_side  = torch.autograd.grad((1-Theta)*H, X, grad_outputs=torch.ones_like(H*(1-Theta)), create_graph=True)[0]
    residual  = left_hand_side- righ_hand_side

    return torch.mean(residual**2)

def residual_void_function(model, X):
    Results = model(X)
    P = Results[:,0]
    Theta = Results[:,1]

    residual_void = P+Theta-torch.sqrt(P**2+Theta**2)

    return torch.mean(residual_void**2)

def boundary_condition_loss_function(model, boundary_conditions, boundary_conditions_first_derivative):
    loss = torch.zeros((), device=DEVICE)

    x_t_bc,void_bc, x_p_bc, p_bc = boundary_conditions

    if len(x_t_bc) > 0:
        
        x_t_bc = torch.as_tensor(x_t_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        void_bc = torch.as_tensor(void_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        Theta = model(x_t_bc)[:,1]
       
        
        loss = loss + torch.mean((Theta - void_bc) ** 2) 

    if len(x_p_bc)>0:

        x_p_bc = torch.as_tensor(x_p_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        p_bc = torch.as_tensor(p_bc, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        
        P = model(x_p_bc)[:,0]
        loss = loss + torch.mean((P - p_bc) ** 2) 

    return loss


#NETWORK CREATION
#NETWORK CREATION
pinn = Pinns_Reynolds(input_dim=1,output_dim=2,
                          n_hidden_layers=n_hidden_layers,
                          loss_residual_DE=residual_de_function,
                          n_nodes_per_layer=n_nodes_per_layer,
                          epochs=epochs,
                          lr= lr,
                          loss_boundary = boundary_condition_loss_function,
                          activation_hidden_layer=activation_hidden,
                          loss_void_function= residual_void_function,
                          loss_P= loss_negative_pressure,
                          alpha = 0.1
                          )


#EQUATION SOLUTION 


# CONSTANTS 
Void_Xa = 0
Hb = 1.201
H0 = 1
Xa = -3
Xb  = np.sqrt(2*(Hb-1))


#BOUNDARY CONDITIONS
X_Theta_bound = np.array([Xa]) 
X_P_bound = np.array([Xa,Xb]) 
P_bound = np.array([0,0]) 
Theta_bound = np.array([Void_Xa]) 
boundary_conditions = X_Theta_bound,Theta_bound,X_P_bound,P_bound

X_bound_deriv = np.array([])
P_bound_deriv = np.array([]) #normalisation
Theta_bound_deriv = np.array([])
boundary_conditions_derivatives = X_bound_deriv,P_bound_deriv,Theta_bound_deriv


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
H0 = 1
P_diff = solve_iterative(x, H0) 


#INFERENCE

results = pinn.predict(x)
P_net = results[:,0]    # entrée normalisée
theta = results[:,1] 
#Résolution différence finie


#FIGURE FOR INFERENCE RESULT
plt.figure()

plt.plot(x, P_net,label = "Network prediction ")
plt.plot(x,P_diff,label = "Finite differences")
plt.plot(x,theta,label = " Theta")

plt.legend()
plt.ylabel('Pressure')
plt.xlabel('X')
file_name = f"OUTPUT_{str(activation_hidden)}_{n_hidden_layers}hidden_{n_nodes_per_layer}n_nodes_per_layer_weight{epochs}epoch_{lr}lr_{n_collocation_points}collocation.png"
plt.savefig(file_name)



