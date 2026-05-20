import torch
import numpy as np
import random
from Utils.Utils import innerProduct
import copy
from Params import args

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def has_review_masks(model):
    return hasattr(model, 'review_adj_mask1_train') and model.review_adj_mask1_train.numel() > 0

def finite_nonzero(tensor):
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    return tensor, tensor[torch.abs(tensor) > 0]

def pruning_threshold(values, prune_percent):
    if values.numel() == 0:
        return None
    sorted_values, _ = torch.sort(values.abs())
    threshold_index = min(int(values.numel() * prune_percent), values.numel() - 1)
    return sorted_values[threshold_index]

def setup_seed(seed):

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)
        
def print_args(args, str_num=80):
    for arg, val in args.__dict__.items():
        print(arg + '.' * (str_num - len(arg) - len(str(val))) + str(val))
    print()


def get_mask_distribution(Models, handler, args,   if_numpy=False, use_tea2drop_edges=False, use_mTea2drop_edges=True, use_adj_mask_aug=False):
    if args.train_middle_model:
        model = Models.middle_teacher
    else:    
        model = Models.student

    adj_mask_tensor = model.adj_mask1_train.detach().flatten() # Flattens input by reshaping it into a one-dimensional tensor
    adj_mask_tensor = torch.nan_to_num(adj_mask_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    ori_adj_mask_tensor = adj_mask_tensor
    adj_mask_tensor, adj_mask_tensor_nnz = finite_nonzero(adj_mask_tensor)


    if use_adj_mask_aug:
        if use_mTea2drop_edges:
            Uembs, Iembs = Models.middle_teacher(handler.adj_closure)
            embs = torch.concat([Uembs.detach(), Iembs.detach()], dim=0).detach()

        elif  use_tea2drop_edges:
            Uembs, Iembs = Models.teacher(handler.adj_tea)
            embs = torch.concat([Uembs.detach(), Iembs.detach()], dim=0).detach()

        else:
            if args.train_middle_model:
                embs = Models.middle_teacher(handler.adj_closure, getTogether=True).detach()                
            else:
                embs = Models.student(handler.adj_stu, getTogether=True).detach()
    
        rows = handler.indices[0]
        cols = handler.indices[1]

        usrs_embs = embs[rows]
        items_embs = embs[cols]


        if args.use_tanh2aug:
            adj_mask_aug1 =  args.adj_mask_aug1 * innerProduct(usrs_embs, items_embs).tanh()
        else:
            adj_mask_aug1 =  args.adj_mask_aug1 * innerProduct(usrs_embs, items_embs).sigmoid()


        if args.use_SM_edgeW2aug:
            smTea_adj =  handler.adj_closure.set_value(Models.middle_teacher.adj_mask1_train).to_torch_sparse_coo_tensor()
            stu_adj =  handler.adj_stu.set_value(torch.ones(handler.adj_stu.nnz()).to(device)).to_torch_sparse_coo_tensor()
            adj_mask_aug2_smat = smTea_adj * stu_adj
            adj_mask_aug2 = adj_mask_aug2_smat.coalesce().values()
            # print("Debug ############args.use_SM_edgeW2aug#############, ", args.use_SM_edgeW2aug, type(args.use_SM_edgeW2aug))
            adj_mask_aug = adj_mask_aug1 + args.adj_mask_aug2 * adj_mask_aug2
        else:
            adj_mask_aug = adj_mask_aug1

        if args.adj_weights_abs:
            adj_mask_tensor_aug = (torch.abs(adj_mask_tensor) + adj_mask_aug) * model.adj_mask2_fixed.detach()
        else:
            adj_mask_tensor_aug = (adj_mask_tensor + adj_mask_aug) * model.adj_mask2_fixed.detach()

        ori_adj_mask_tensor_aug, adj_mask_tensor_nnz_aug = finite_nonzero(adj_mask_tensor_aug)
        if adj_mask_tensor_nnz_aug.numel() == 0:
            ori_adj_mask_tensor_aug = ori_adj_mask_tensor
            adj_mask_tensor_nnz_aug = adj_mask_tensor_nnz
    else:
        ori_adj_mask_tensor_aug = adj_mask_tensor                
        adj_mask_tensor_nnz_aug = adj_mask_tensor_nnz

    if has_review_masks(model):
        review_adj_mask_tensor = model.review_adj_mask1_train.detach().flatten()
        ori_review_adj_mask_tensor, review_adj_mask_tensor_nnz = finite_nonzero(review_adj_mask_tensor)
    else:
        review_adj_mask_tensor_nnz = torch.empty(0, device=adj_mask_tensor.device)
        ori_review_adj_mask_tensor = torch.empty(0, device=adj_mask_tensor.device)
    

    embeds = torch.concat([model.uEmbeds, model.iEmbeds], axis=0)
    embeds = embeds.flatten()
    nonzero = torch.abs(embeds) > 0
    emb_mask_tensor_nnz = embeds[nonzero]

    
    if if_numpy:
        return adj_mask_tensor_nnz.detach().cpu().numpy(), ori_adj_mask_tensor.detach().cpu().numpy(),  adj_mask_tensor_nnz_aug.detach().cpu().numpy() ,ori_adj_mask_tensor_aug.detach().cpu().numpy(), review_adj_mask_tensor_nnz.detach().cpu().numpy(), ori_review_adj_mask_tensor.detach().cpu().numpy(), emb_mask_tensor_nnz.detach().cpu().numpy()
    else:
        return adj_mask_tensor_nnz.detach(), ori_adj_mask_tensor.detach(), adj_mask_tensor_nnz_aug.detach(), ori_adj_mask_tensor_aug.detach(), review_adj_mask_tensor_nnz.detach(), ori_review_adj_mask_tensor.detach(), emb_mask_tensor_nnz.detach()
    


def get_each_mask(mask_weight_tensor, threshold, torch_sparse=False):
    
    if torch_sparse:
        row, col, mask_weight_tensor = mask_weight_tensor.coo()


    ones  = torch.ones_like(mask_weight_tensor)
    zeros = torch.zeros_like(mask_weight_tensor) 
    abs_weight = mask_weight_tensor.abs()
    mask = torch.where((abs_weight >= threshold) & (abs_weight > 0), ones, zeros)

    if torch_sparse:
        res = torch_sparse.SparseTensor(row=row,col=col,value=mask)
    
    else:
        res = mask
    return res

def drop_dims(mask_weight_tensor, threshold, torch_sparse=False):
    
    if torch_sparse:
        row, col, mask_weight_tensor = mask_weight_tensor.coo()
    zeros = torch.zeros_like(mask_weight_tensor) 
    abs_weight = mask_weight_tensor.abs()
    mask = torch.where((abs_weight >= threshold) & (abs_weight > 0), mask_weight_tensor, zeros)

    if torch_sparse:
        res = torch_sparse.SparseTensor(row=row,col=col,value=mask)    
    else:
        res = mask
    return res


def get_final_mask_epoch(Models, rewind_weight, args, handler,  keep_adj_weights2next_prn=False, use_adj_mask_aug=True, use_adj_random_pruning=False, use_emb_random_pruning=False, epoch=None, prn=None):
    if args.train_middle_model:
        model = Models.middle_teacher
    else:
        model = Models.student

    adj_percent = args.pruning_percent_adj

    emb_percent = args.pruning_percent_emb

    adj_mask_tensor_nnz, ori_adj_mask_tensor,  adj_mask_tensor_nnz_aug, ori_adj_mask_tensor_aug, review_adj_mask_tensor_nnz, ori_review_adj_mask_tensor, emb_mask_tensor_nnz =\
        get_mask_distribution(Models, handler, args, if_numpy=False, use_tea2drop_edges=args.use_tea2drop_edges, use_mTea2drop_edges=args.use_mTea2drop_edges, use_adj_mask_aug=use_adj_mask_aug)
                                                 

    if not use_adj_random_pruning:
        if use_adj_mask_aug:
            adj_thre_aug = pruning_threshold(adj_mask_tensor_nnz_aug, adj_percent)
        else:
            adj_thre = pruning_threshold(adj_mask_tensor_nnz, adj_percent)

        if review_adj_mask_tensor_nnz.numel() > 0:
            review_adj_thre = pruning_threshold(review_adj_mask_tensor_nnz, adj_percent)
        else:
            review_adj_thre = None

    if not use_emb_random_pruning:
        emb_thre = pruning_threshold(emb_mask_tensor_nnz, emb_percent)



    mask_dict = {}
    ori_adj_mask = model.adj_mask1_train.detach()
    ori_review_adj_mask = model.review_adj_mask1_train.detach() if has_review_masks(model) else None
    ori_uEmbeds = model.uEmbeds.detach()
    ori_iEmbeds = model.iEmbeds.detach()
    ori_embeds = torch.concat([ori_uEmbeds, ori_iEmbeds], axis=0)



    if keep_adj_weights2next_prn:
        rewind_weight['adj_mask1_train'] = drop_dims(ori_adj_mask, adj_thre, torch_sparse=False)
        rewind_weight['adj_mask2_fixed'] = get_each_mask(ori_adj_mask, adj_thre, torch_sparse=False)#    rewind_weight['adj_mask1_train']
        if has_review_masks(model) and not use_adj_random_pruning:
            rewind_weight['review_adj_mask1_train'] = drop_dims(ori_review_adj_mask, review_adj_thre, torch_sparse=False)
            rewind_weight['review_adj_mask2_fixed'] = get_each_mask(ori_review_adj_mask, review_adj_thre, torch_sparse=False)
    else:
        if use_adj_random_pruning:        
                ori_adj_fixed_mask_tensor = copy.deepcopy(model.adj_mask2_fixed.detach())
                rewind_weight['adj_mask2_fixed'] = get_each_mask_random(ori_adj_fixed_mask_tensor, ori_adj_fixed_mask_tensor.nonzero(), adj_percent)
                rewind_weight['adj_mask1_train'] = rewind_weight['adj_mask2_fixed']            
                if has_review_masks(model):
                    ori_review_adj_fixed_mask_tensor = copy.deepcopy(model.review_adj_mask2_fixed.detach())
                    rewind_weight['review_adj_mask2_fixed'] = get_each_mask_random(ori_review_adj_fixed_mask_tensor, ori_review_adj_fixed_mask_tensor.nonzero(), adj_percent)
                    rewind_weight['review_adj_mask1_train'] = rewind_weight['review_adj_mask2_fixed']

        else:
            if use_adj_mask_aug:
                if adj_thre_aug is None:
                    rewind_weight['adj_mask1_train'] = copy.deepcopy(model.adj_mask2_fixed.detach())
                    rewind_weight['adj_mask2_fixed'] = copy.deepcopy(model.adj_mask2_fixed.detach())
                else:
                    rewind_weight['adj_mask1_train'] = get_each_mask(ori_adj_mask_tensor_aug, adj_thre_aug, torch_sparse=False)
                    rewind_weight['adj_mask2_fixed'] = rewind_weight['adj_mask1_train']
            else:
                if adj_thre is None:
                    rewind_weight['adj_mask1_train'] = copy.deepcopy(model.adj_mask2_fixed.detach())
                    rewind_weight['adj_mask2_fixed'] = copy.deepcopy(model.adj_mask2_fixed.detach())
                else:
                    rewind_weight['adj_mask1_train'] = get_each_mask(ori_adj_mask_tensor, adj_thre, torch_sparse=False)
                    rewind_weight['adj_mask2_fixed'] = rewind_weight['adj_mask1_train']
            if has_review_masks(model):
                if review_adj_thre is None:
                    rewind_weight['review_adj_mask1_train'] = copy.deepcopy(model.review_adj_mask2_fixed.detach())
                    rewind_weight['review_adj_mask2_fixed'] = copy.deepcopy(model.review_adj_mask2_fixed.detach())
                else:
                    rewind_weight['review_adj_mask1_train'] = get_each_mask(ori_review_adj_mask_tensor, review_adj_thre, torch_sparse=False)
                    rewind_weight['review_adj_mask2_fixed'] = rewind_weight['review_adj_mask1_train']


    if use_emb_random_pruning :
        emb_fixed_mask = copy.deepcopy(model.emb_mask2_fixed.detach())
        
        pruned_embs, pruned_fixed_mask = drop_dims_random(ori_embeds, emb_fixed_mask, emb_percent)
        rewind_weight['uEmbeds'] = pruned_embs[:args.user]
        rewind_weight['iEmbeds'] = pruned_embs[args.user:]
        rewind_weight['emb_mask2_fixed'] = pruned_fixed_mask # get_each_mask(ori_embeds, emb_thre, torch_sparse=False) # rewind_weight['emb_mask1_train']

    else:
        if emb_thre is None:
            rewind_weight['uEmbeds'] = ori_uEmbeds
            rewind_weight['iEmbeds'] = ori_iEmbeds
            rewind_weight['emb_mask2_fixed'] = copy.deepcopy(model.emb_mask2_fixed.detach())
        else:
            rewind_weight['uEmbeds'] = drop_dims(ori_uEmbeds, emb_thre, torch_sparse=False)
            rewind_weight['iEmbeds'] = drop_dims(ori_iEmbeds, emb_thre, torch_sparse=False)        
        #rewind_weight['emb_mask1_train'] = get_each_mask(ori_emb_mask, emb_thre, torch_sparse=False)
            rewind_weight['emb_mask2_fixed'] = get_each_mask(ori_embeds, emb_thre, torch_sparse=False) # rewind_weight['emb_mask1_train']

    
   

    adj_nonzero =  rewind_weight['adj_mask2_fixed'].sum()
    adj_total = model.adj_mask2_fixed.numel()
    if has_review_masks(model):
        adj_nonzero = adj_nonzero + rewind_weight['review_adj_mask2_fixed'].sum()
        adj_total = adj_total + model.review_adj_mask2_fixed.numel()
    edge_spar = adj_nonzero * 100 / adj_total

    # wei_spar = -1.

    emb_nonzero = rewind_weight['emb_mask2_fixed'].sum()
    emb_all = rewind_weight['emb_mask2_fixed'].numel()

    emb_spar = emb_nonzero * 100 / emb_all

    # return rewind_weight, edge_spar, wei_spar, emb_spar
    return rewind_weight, edge_spar, emb_spar

    
def get_each_mask_random(ori_fixed_mask_tensor, tensor_nonzero, prune_percent):
    
    nnz_elem_total = tensor_nonzero.shape[0]
    pruned_num = int(nnz_elem_total * prune_percent)

    index = random.sample( list(range(nnz_elem_total)) , pruned_num)
    index.sort()
    pruned_tensor_idx = tensor_nonzero[index].tolist() #tensor_nonzero is a 1-D idx tensor of nnz elements

    for i in pruned_tensor_idx:
        ori_fixed_mask_tensor[i] = 0      

    return ori_fixed_mask_tensor

def drop_dims_random(ori_tensor, ori_fixed_mask, prune_percent):
    fixed_mask_nonzero_idx = ori_fixed_mask.nonzero()

    nnz_elem_total = fixed_mask_nonzero_idx.shape[0]
    pruned_num = int(prune_percent * nnz_elem_total)

    index = random.sample(list(range(nnz_elem_total)), pruned_num)
    index.sort()

    pruned_tensor_idx = fixed_mask_nonzero_idx[index].tolist() #tensor_nonzero is a 2-D idx tensor of nnz elements            

    for i, j in pruned_tensor_idx:
        ori_fixed_mask[i][j] = 0  

    masked_tensor = ori_fixed_mask * ori_tensor

    return masked_tensor, ori_fixed_mask


def drop_dims(mask_weight_tensor, threshold, torch_sparse=False):
    
    if torch_sparse:
        row, col, mask_weight_tensor = mask_weight_tensor.coo()

    zeros = torch.zeros_like(mask_weight_tensor) 
    abs_weight = mask_weight_tensor.abs()
    mask = torch.where((abs_weight >= threshold) & (abs_weight > 0), mask_weight_tensor, zeros)

    if torch_sparse:
        res = torch_sparse.SparseTensor(row=row,col=col,value=mask)
    
    else:
        res = mask
    return res


def print_sparsity(model, torch_sparse=False, have_weight=False):

    if torch_sparse:
        adj_nonzero = model.adj_nonzero
        adj_mask_nonzero = model.adj_mask2_fixed.nnz()
        edge_spar = adj_mask_nonzero * 100 / adj_nonzero

    else:
        adj_nonzero = model.adj_nonzero
        adj_mask_nonzero = model.adj_mask2_fixed.sum().item()
        review_nonzero = 0
        review_total = 0
        if has_review_masks(model):
            review_nonzero = model.review_adj_mask2_fixed.sum().item()
            review_total = model.review_adj_nonzero
        edge_spar = (adj_mask_nonzero + review_nonzero) * 100 / (adj_nonzero + review_total)
        print(int(adj_mask_nonzero))
        print(torch.nonzero(model.adj_mask2_fixed).shape[0])
        if has_review_masks(model):
            print("Review edge masks:", int(review_nonzero), torch.nonzero(model.review_adj_mask2_fixed).shape[0])

    emb_mask_total = model.emb_mask2_fixed.numel()
    emb_mask_nonzero = model.emb_mask2_fixed.sum().item()

    emb_spar = emb_mask_nonzero * 100. / emb_mask_total

    print("-" * 100)
    print("Sparsity: Adj+Review:[{:.2f}%] | Emb:[{:.2f}%]".format(edge_spar,emb_spar ))    
    print("-" * 100)

    # wei_spar = -1.

    # return edge_spar, wei_spar, emb_spar
    return edge_spar, emb_spar


        
