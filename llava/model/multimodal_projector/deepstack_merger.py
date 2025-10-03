
import torch
import torch.nn as nn
from llava.model.activations.aglu import UniRect

class Deepstack_Merger(nn.Module):
    def __init__(self, config):
        super().__init__()
        base_module = [nn.LayerNorm(config.mm_hidden_size), nn.Linear(config.mm_hidden_size, config.hidden_size), UniRect(), nn.Linear(config.hidden_size, config.hidden_size)]
        self.proj = nn.Sequential(*base_module)
        self.cos = torch.nn.CosineSimilarity(dim=1)


    def forward(self,vis_feat_list, llm_feat, image_id_pos):

        avg_vis_pooled_list = [vis_feat.mean(dim=1) for vis_feat in vis_feat_list]
        l_vis = vis_feat_list[0].shape[1] # get visual seq length

        for i, (b_id, l_id) in enumerate(zip(*image_id_pos)):
            l_vis_this = min(llm_feat.shape[1], l_id+l_vis) - l_id
            avg_llm_pooled = llm_feat[b_id:b_id+1, l_id:l_id+l_vis, :].mean(dim=1)
            similarity  = [self.cos(avg_llm_pooled, avpl[i][:l_vis_this]).item() for avpl in avg_vis_pooled_list]
            index = similarity.index(max(similarity))
            llm_feat[b_id, l_id:l_id+l_vis] += avg_vis_pooled_list[index][i][:l_vis_this]


        return llm_feat