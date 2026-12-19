def generate_rfem(self, input_ids, attention_mask, start_layer=1, sep_ids=None, index=None):
        self.model.zero_grad()
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
        model_layer = self.model.bert.encoder.layer
        layers = len(model_layer)
        attention_maps = []

        for i in range(start_layer, layers):
            attention = model_layer[i].attention.self.get_attn().detach()
            residual_att = torch.eye(attention.size(-1)).cuda()
            residual_att = residual_att.unsqueeze(0)

            attention = attention + residual_att
            if i ==start_layer:
                joint_attentions = attention
            else:
                joint_attentions = torch.matmul(joint_attentions, attention)
    
        attribution_map = self.get_fem(joint_attentions[:,:, :], attention_mask, soft_mask = False)
        attribution_map[0][:, 0, 0] = 0  # Setting the cls attribution to 0
        return attribution_map[0][:, 0]

    def get_fem(self, feature_map,attention_mask, soft_mask= False):
        self.sigma = 0
        self.binary_maps = self.get_binary_map(feature_map, attention_mask, soft_mask=soft_mask)
        feat_maps = self.weighted_feature_map(feature_map)
        return feat_maps

    def weighted_feature_map(self, attention_map):
        """
        this weigths the binary map based on original feature map
        """
        batch_size, N_channels, H_layer, W_layer  = attention_map.shape
        channel_weights = torch.amax(attention_map, dim=(2,3))  
        feat_map = torch.zeros((batch_size, 1, H_layer, W_layer)).cuda()
        for b in range(batch_size):
            for channel in range(N_channels): 
                feat_map[b,0] += channel_weights[b,channel] * self.binary_map[b,channel]
            feat_map[b,0] = feat_map[b]/feat_map[b].abs().max()
        return feat_map
    
    def get_binary_map(self, attention_map, attention_mask,soft_mask = False): 
        '''
        generates binary map of feature map by thresholding 
        input:  tensor 
        output: tensor
        '''
        batch_size, N_channels, H_layer, W_layer  = attention_map.shape
        content_mask = torch.zeros((batch_size, H_layer, W_layer), dtype=torch.bool, device=attention_map.device)
        for b in range(batch_size):
            seq_len = int(attention_mask[b].sum().item())
            
            if seq_len > 2:
                content_mask[b, 1:seq_len-1, 1:seq_len-1] = True
            else:
                content_mask[b, :, :] = True

        expanded_mask = content_mask.unsqueeze(1).expand(-1, N_channels, -1, -1)
        valid_count = expanded_mask.sum(dim=(2,3), keepdim=True).clamp(min=1)
        masked_map = attention_map.masked_fill(~expanded_mask, 0.0)
        attn_mean = masked_map.sum(dim=(2,3), keepdim=True) / valid_count
        variance_map = ((attention_map - attn_mean)**2).masked_fill(~expanded_mask, 0.0)
        attn_var = variance_map.sum(dim=(2,3), keepdim=True) / valid_count
        attn_std = torch.sqrt(attn_var + 1e-8)  
        threshold = attn_mean + (self.sigma * attn_std)
        self.binary_map = (attention_map > threshold).float()
        return self.binary_map

