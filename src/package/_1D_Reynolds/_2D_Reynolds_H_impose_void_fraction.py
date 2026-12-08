
from pinns_creation.PINNS_Reynolds_H_starved_2D import Pinns_Reynolds
from package._1D_Reynolds._1D_Reynolds_diff_finie import solve_iterative
from analytical_solution_1D import analytical_solution
import functools
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from torch import nn
from torch.quasirandom import SobolEngine


#SEED TO ENSURE ITS REPRODUCTIBLE
torch.manual_seed(0)

#IF THE COMPUTER HAS A GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#PATH FOR PLOTS
dossier = Path("outputs/graphs")

#HYPERPARAMETERS
n_hidden_layers = 3
n_nodes_per_layer = 20
activation_hidden = nn.Tanh()


#TRAINING PARAMETERS
epochs = 4000
lr = 1e-3

#LOSS FUNCTIONS

#on créer la régularisation, on fait la somme des carré des paramètres du modèle
def loss_regularisation_function(model: nn.Module):
    reg = torch.zeros((), device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        if "weight" in name:                      # on régularise les poids, pas les biais
            reg = reg + torch.sum(p.pow(2))
    return reg


def H_function(model,X,Y): #the fluid's height (adimensionalised)
    global H0 
    H = H0 + (X**2)/2 + (Y**2)/2

    return H


def residual_de_function(model, X,Y):
    XY = torch.cat([X,Y],dim=1)
    output =  model(XY)
    P = output[:, 0].unsqueeze(1)   # (N,) -> (N,1)
    Theta = output[:, 1].unsqueeze(1)  

    H = H_function(model,X,Y)
    dP_dX = torch.autograd.grad(P, X, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    dP_dY = torch.autograd.grad(P, Y, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    left_hand_side_X = torch.autograd.grad(dP_dX*H**3, X, grad_outputs=torch.ones_like(dP_dX*H**3), create_graph=True)[0]
    left_hand_side_Y = torch.autograd.grad(dP_dY*H**3, Y, grad_outputs=torch.ones_like(dP_dY*H**3), create_graph=True)[0]
    righ_hand_side  = torch.autograd.grad((1-Theta)*H, X, grad_outputs=torch.ones_like(H*(1-Theta)), create_graph=True)[0]

    residual  = left_hand_side_X+left_hand_side_Y- righ_hand_side

    return torch.mean(residual**2)

def residual_void_function(model, X,Y):

    XY = torch.cat([X,Y],dim=1)
    Results = model(XY)
    P = Results[:,0].unsqueeze(1)   # (N,) -> (N,1)
    Theta = Results[:,1].unsqueeze(1)   # (N,) -> (N,1)

    residual_void = P+Theta-torch.sqrt(P**2+Theta**2+ 1e-12 )

    return torch.mean(residual_void**2)

def boundary_condition_loss_function(model, boundaries, P_boundaries ,Void_entry):
    loss = torch.zeros((), device=DEVICE)

    left_boudary, right_boundary, top_boundary, bottom_boundary = boundaries 
    P_left,P_right, P_top, P_bottom = P_boundaries

    P_left_network = model(left_boudary)[:,0].unsqueeze(1)
    loss += torch.mean((P_left_network-P_left)**2) 

    P_right_network = model(right_boundary)[:,0].unsqueeze(1)
    loss += torch.mean((P_right_network-P_right)**2) 

    P_top_network = model(top_boundary)[:,0].unsqueeze(1)
    loss += torch.mean((P_top_network-P_top)**2) 

    P_bottom_network = model(bottom_boundary)[:,0].unsqueeze(1)
    loss += torch.mean((P_bottom_network-P_bottom)**2) 

    Void_entry_network = model(left_boudary)[:,1].unsqueeze(1)
    loss += torch.mean((Void_entry_network-Void_entry)**2)

    return loss


#NETWORK CREATION
#NETWORK CREATION
pinn = Pinns_Reynolds(input_dim=2,output_dim=2,
                          n_hidden_layers=n_hidden_layers,
                          loss_residual_DE=residual_de_function,
                          n_nodes_per_layer=n_nodes_per_layer,
                          epochs=epochs,
                          lr= lr,
                          loss_boundary = boundary_condition_loss_function,
                          activation_hidden_layer=activation_hidden,
                          loss_void_function= residual_void_function,
                          alpha = 0.1
                          )


#EQUATION SOLUTION 


# CONSTANTS 

H0 = 1
X_min = -5
X_max = 5
Y_min = -5
Y_max = 5
Void_entry_left = 0.8

N_point_bound = 100

#BOUNDARY CONDITIONS
X_min_temp = (torch.ones(N_point_bound)*X_min).unsqueeze(1)
X_max_temp = (torch.ones(N_point_bound)*X_max).unsqueeze(1)
Y_min_temp = (torch.ones(N_point_bound)*Y_min).unsqueeze(1)
Y_max_temp = (torch.ones(N_point_bound)*Y_max).unsqueeze(1)

Y_temp = torch.linspace(Y_min,Y_max,N_point_bound).unsqueeze(1)
X_temp = torch.linspace(X_min,X_max,N_point_bound).unsqueeze(1)

left_boudary  = torch.cat([X_min_temp,Y_temp],dim = -1)
right_boundary = torch.cat([X_max_temp,Y_temp],dim = -1)
top_boundary = torch.cat([X_temp,Y_max_temp],dim = -1)
bottom_boundary = torch.cat([X_temp,Y_min_temp],dim = -1)

boundaries = left_boudary, right_boundary, top_boundary, bottom_boundary

P_left = torch.zeros(N_point_bound).unsqueeze(1)
P_right = torch.zeros(N_point_bound).unsqueeze(1)
P_top = torch.zeros(N_point_bound).unsqueeze(1)
P_bottom = torch.zeros(N_point_bound).unsqueeze(1)

P_boundaries = P_left,P_right, P_top, P_bottom

void_entry = (torch.ones(N_point_bound)*Void_entry_left).unsqueeze(1)



#COLLOCATION POINTS
#rajouter seed 

N_collocation = 2048 #en point par unité d'abcisse X 


#VISUALIZATION

nx, ny = 100, 100
x = torch.linspace(X_min, X_max, nx)
y = torch.linspace(Y_min, Y_max, ny)
Xg, Yg = torch.meshgrid(x, y, indexing="ij")
print(Xg.shape)
print(Xg)
print(Xg.reshape(-1, 1))
XY_visu = torch.cat([Xg.reshape(-1, 1), Yg.reshape(-1, 1)], dim=1)
print(XY_visu)


#TRAINING AND COMPUTING THE LOSS
if __name__ == "__main__": #on fait l'entrainement que si on le veut vraiment
    losses = pinn.fit(boundaries,P_boundaries,void_entry,N_collocation, X_min, X_max, Y_min, Y_max) 

#SAUVEGARDE DES POIDS DU MODELE
PATH = "current_best_model"
torch.save(pinn.state_dict(), PATH)


#INFERENCE

P_grid = pinn.predict(XY_visu)[:, 0].reshape(Xg.shape)

#ANALYTICAL


#FIGURE FOR INFERENCE RESULT
fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
surf = ax.plot_surface(Xg.numpy(), Yg.numpy(), P_grid,cmap="coolwarm")
fig.colorbar(surf, shrink=0.5, aspect=5)
plt.ylabel('Y')
plt.xlabel('X')
file_name = f"2D_OUTPUT_{str(activation_hidden)}_{n_hidden_layers}hidden_{n_nodes_per_layer}n_nodes_per_layer_weight{epochs}epoch_{lr}lr_{N_collocation}collocation.png"
plt.show()



