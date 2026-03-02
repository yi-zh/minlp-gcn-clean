import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from src.gcn.utils import transposeCSRmatrix

# class GCNPreNormLayer(nn.Module):
#     def __init__(self, in_features, out_features, normalize='layer'):
#         super(GCNPreNormLayer, self).__init__()
#
#         # Define the linear transformation
#         self.linear = nn.Linear(in_features, out_features)
#
#         # Define normalization based on user choice
#         if normalize == 'batch':
#             self.norm = nn.BatchNorm1d(in_features)  # Batch normalization
#         elif normalize == 'layer':
#             self.norm = nn.LayerNorm(in_features)  # Layer normalization
#         else:
#             raise ValueError("Unsupported normalization type. Choose 'batch' or 'layer'.")
#
#     def forward(self, node_features):
#         # Apply pre-normalization to the node features
#         normalized_features = self.norm(node_features)
#
#         # Apply the linear transformation to the aggregated features
#         output = self.linear(normalized_features)
#
#         return output


class GCNSelfEmbeddingLayer(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super(GCNSelfEmbeddingLayer, self).__init__()

        # Pre-normalization layer (LayerNorm across features for each node)
        self.pre_norm = nn.LayerNorm(input_dim)

        # First linear layer: n * 3 -> n * k
        self.fc1 = nn.Linear(input_dim, embed_dim)

        # Final linear layer: n * k -> n * k
        self.fc2 = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        # Input: n * 3
        x = self.pre_norm(x)  # Pre-normalization step

        # Apply the first linear layer: n * 3 -> n * k
        x = torch.relu(self.fc1(x))  # You can use any activation function here

        # Apply the second linear layer: n * k -> n * k
        # x = torch.relu(self.fc2(x))  # Activation function (optional)

        return x

    def get_weight(self):
        return self.fc1.weight

class GCNBipartiteConvolutionLayer(nn.Module):
    def __init__(self, input_dim_A, input_dim_B, embed_dim):
        super(GCNBipartiteConvolutionLayer, self).__init__()

        # Linear layers to transform the features of type A and type B nodes
        self.fc_A = nn.Linear(input_dim_A, embed_dim)  # For type A node features
        self.fc_B = nn.Linear(input_dim_B, embed_dim)  # For type B node features
        self.sum = GCNSelfEmbeddingLayer(embed_dim, embed_dim)
        self.tmatmul = 0.0

    def forward(self, features_A, features_B, adj):
        """
        features_A: (num_A, N_A), features for nodes of type A
        features_B: (num_B, N_B), features for nodes of type B
        adj: (num_B, num_A), adjacency matrix connecting nodes B to nodes A
        """
        # Apply linear transformation to the features of type B nodes
        transformed_A = self.fc_A(features_A)  # Shape: (num_A, embed_dim)

        # Aggregate A node features to B nodes
        tt = time.time()
        agg_features_A = torch.sparse.mm(adj, transformed_A)# Shape: (num_B, embed_dim)
        self.tmatmul += time.time() - tt

        # Apply linear transformation to the features of type B nodes
        transformed_B = self.fc_B(features_B)  # Shape: (num_B, embed_dim)

        # Combine the transformed B features with the aggregated A features
        sum_features_B = transformed_B + agg_features_A  # Shape: (num_B, embed_dim)

        out_features_B = self.sum(sum_features_B) # Shape: (num_B, embed_dim)
        # logging.info("matmul time: {}".format(self.tmatmul))
        return out_features_B

class GCNMergeConvolution(nn.Module):
    def __init__(self, input_dim_A, input_dim_B, embed_dim):
        super(GCNMergeConvolution, self).__init__()

        # Linear layers to transform the features of type A and type B nodes
        self.fc_A = nn.Linear(input_dim_A, embed_dim)  # For type A node features
        self.fc_B = nn.Linear(input_dim_B, embed_dim)  # For type B node features
        self.agg = nn.Linear(embed_dim, embed_dim)
        self.sum = GCNSelfEmbeddingLayer(embed_dim, embed_dim)
        self.tmatmul = 0.0

    def forward(self, features_A, features_B):
        """
        features_A: (num_A, N_A), features for nodes of type A
        features_B: (num_B, N_B), features for nodes of type B
        adj: (num_B, num_A), adjacency matrix connecting nodes B to nodes A
        """
        # Apply linear transformation to the features of type B nodes
        transformed_A = self.fc_A(features_A)  # Shape: (num_A, embed_dim)
        aggregated_A = self.agg(transformed_A)

        # Apply linear transformation to the features of type B nodes
        transformed_B = self.fc_B(features_B)  # Shape: (num_B, embed_dim)

        out_features = self.sum(aggregated_A + transformed_B) # Shape: (num_B, embed_dim)
        # logging.info("matmul time: {}".format(self.tmatmul))
        return out_features

# class GCNLayer(nn.Module):
#     def __init__(self, in_features, out_features, use_bias=True):
#         super(GCNLayer, self).__init__()
#         self.weight = nn.Parameter(torch.FloatTensor(torch.zeros(size=(in_features, out_features))))
#         if use_bias:
#             self.bias = nn.Parameter(torch.FloatTensor(torch.zeros(size=(out_features,))))
#         else:
#             self.register_parameter('bias', None)
#
#         self.initialize_weights()
#
#     def initialize_weights(self):
#         nn.init.xavier_uniform_(self.weight)
#         if self.bias is not None:
#             nn.init.zeros_(self.bias)
#
#     def forward(self, x, adj):
#         x = x @ self.weight
#         if self.bias is not None:
#             x += self.bias
#
#         return torch.sparse.mm(adj, x)

class GCNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GCNLayer, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        xx = self.fc(x)
        return F.relu(xx)

class GCNAttentionLayer(nn.Module):
    def __init__(self, input_dim):
        super(GCNAttentionLayer, self).__init__()
        # Attention mechanism: a simple fully connected layer
        self.attn_fc = nn.Linear(input_dim, 1)  # Output one attention score per node
        self.attn_scores = None

    def forward(self, node_features):
        """
        node_features: (N, K) where N is the number of nodes and K is the feature dimension
        """
        # Compute attention scores for each node (N, 1)
        attn_scores = self.attn_fc(node_features)  # Shape: (N, 1)
        attn_scores = F.softmax(attn_scores, dim=0)  # Normalize attention scores
        self.attn_scores = attn_scores

        # Apply the attention weights to the node features
        weighted_features = attn_scores * node_features  # Shape: (N, K)

        # Sum the weighted features (pooling)
        pooled_features = torch.sum(weighted_features, dim=0)  # Shape: (K,)
        return pooled_features

class GCNAttentionPoolingLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GCNAttentionPoolingLayer, self).__init__()
        # Define GCN layers for each type of node
        self.gcn_A = GCNLayer(input_dim, output_dim)
        self.gcn_B = GCNLayer(input_dim, output_dim)
        self.gcn_C = GCNLayer(input_dim, output_dim)

        # Attention layers for each node type
        self.attn_A = GCNAttentionLayer(output_dim)
        self.attn_B = GCNAttentionLayer(output_dim)
        self.attn_C = GCNAttentionLayer(output_dim)

        self.output = GCNSelfEmbeddingLayer(output_dim, output_dim)

    def forward(self, features_A, features_B, features_C):
        """
        features_A: (N_A, K) Feature matrix for nodes of type A
        features_B: (N_B, K) Feature matrix for nodes of type B
        features_C: (N_C, K) Feature matrix for nodes of type C
        """

        # Apply GCN layers to transform node features
        # out_A = self.gcn_A(features_A)  # Shape: (N_A, K)
        # if features_B != None:
        #     out_B = self.gcn_B(features_B)  # Shape: (N_B, K)
        # if features_C != None:
        #     out_C = self.gcn_C(features_C)  # Shape: (N_C, K)

        # Apply attention-based pooling to aggregate nodes of each type
        pooled_A = self.attn_A(features_A)  # Shape: (K,)
        if features_B != None:
            pooled_B = self.attn_B(features_B)  # Shape: (K,)
        if features_C != None:
            pooled_C = self.attn_C(features_C)  # Shape: (K,)

        # Combine the pooled features from all node types
        if features_B != None and features_C != None:
           combined_features = pooled_A + pooled_B + pooled_C  # Shape: (K,)
        elif features_B != None:
            combined_features = pooled_A + pooled_B  # Shape: (K,)
        elif features_C != None:
            combined_features = pooled_A + pooled_C  # Shape: (K,)
        else:
            combined_features = pooled_A  # Shape: (K,)

        output_features = self.output(combined_features)
        return output_features

class GCNFinalClassifierLayer(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super(GCNFinalClassifierLayer, self).__init__()

        self.hidden = nn.Linear(input_dim, input_dim)

        # Final classification layer (K -> 2 classes)
        self.classifier = nn.Linear(input_dim, 1 if num_classes == 2 else num_classes)
        self.num_classes = num_classes

    def forward(self, features):

        h_features = self.hidden(features)

        # Apply the final classifier to predict the class
        logits = self.classifier(h_features)  # Shape: (2,) for binary classification

        # # Apply softmax to get class probabilities
        if self.num_classes == 2:
            output = torch.sigmoid(logits)
        else:
            output = F.softmax(logits, dim=-1)  # Shape: (2,)
        return output

    def get_weight(self):
        return torch.mm(self.classifier.weight, self.hidden.weight)

class GCN(nn.Module):
    def __init__(self, node_features, hidden_dim, num_classes, dropout, use_bias=True):
        super(GCN, self).__init__()
        self.gcn_1 = GCNLayer(node_features, hidden_dim, use_bias)
        self.gcn_2 = GCNLayer(hidden_dim, num_classes, use_bias)
        self.dropout = nn.Dropout(p=dropout)

    def initialize_weights(self):
        self.gcn_1.initialize_weights()
        self.gcn_2.initialize_weights()

    def forward(self, x, adj):
        x = F.relu(self.gcn_1(x, adj))
        x = self.dropout(x)
        x = self.gcn_2(x, adj)
        return x

class GCNModel(nn.Module):
    def __init__(self, num_v_features, num_c_features, num_o_features, num_p_features, embed_dim, dropout=0.1, num_classes=2, use_bias=True):
        super(GCNModel, self).__init__()
        # Layer 1: self embedding for constraint and variable node
        self.v_embedding = GCNSelfEmbeddingLayer(num_v_features, embed_dim)
        self.c_embedding = GCNSelfEmbeddingLayer(num_c_features, embed_dim)
        self.o_embedding = GCNSelfEmbeddingLayer(num_o_features, embed_dim)
        if num_p_features > 0:
            self.p_embedding = GCNSelfEmbeddingLayer(num_p_features, embed_dim)

        # Layer 2: V-C convolution, V-O convolution
        self.v_c_convolution = GCNBipartiteConvolutionLayer(embed_dim, embed_dim, embed_dim)
        self.v_o_convolution = GCNBipartiteConvolutionLayer(embed_dim, embed_dim, embed_dim)

        # Layer 3: C-V convolution, O-V convolution
        self.c_v_convolution = GCNBipartiteConvolutionLayer(embed_dim, embed_dim, embed_dim)
        self.o_v_convolution = GCNBipartiteConvolutionLayer(embed_dim, embed_dim, embed_dim)

        # Layer 4: (C, V, O, [P]) - P convolution
        self.pooling = GCNAttentionPoolingLayer(embed_dim, embed_dim)
        self.final_convolution = GCNMergeConvolution(embed_dim, embed_dim, embed_dim)

        # Layer 5: Classifier
        self.classifier = GCNFinalClassifierLayer(embed_dim, num_classes = num_classes)
        self.dropout = nn.Dropout(p=dropout)

    # def initialize_weights(self):
    #     self.gcn_1.initialize_weights()
    #     self.gcn_2.initialize_weights()

    def forward(self, input):
        output = []
        for i in input:
            v_features, c_features, o_features, p_features, v_c_adj, v_o_adj = i

            has_c_node = len(c_features) > 0
            has_o_node = len(o_features) > 0
            has_p_node = len(p_features) > 0

            # Layer 1: self embedding for constraint and variable node
            v1_features = self.v_embedding(v_features)
            if has_c_node:
                c1_features = self.c_embedding(c_features)
            if has_o_node:
                o1_features = self.o_embedding(o_features)
            if has_p_node:
                p1_features = self.p_embedding(p_features)

            # Layer 2: V-C convolution, V-O convolution
            if has_c_node:
                c_v_adj = transposeCSRmatrix(v_c_adj)
            if has_o_node:
                o_v_adj = transposeCSRmatrix(v_o_adj)

            if has_c_node:
                c2_features = self.v_c_convolution(v1_features, c1_features, c_v_adj)
            else:
                c2_features = None
            if has_o_node:
                o2_features = self.v_o_convolution(v1_features, o1_features, o_v_adj)
            else:
                o2_features = None

            # Layer 3: C-V convolution, O-V convolution
            if has_c_node and has_o_node:
                v2_features = self.v_c_convolution(c2_features, v1_features, v_c_adj)
                v2_features = self.v_o_convolution(o2_features, v2_features, v_o_adj)
            elif has_o_node:
                v2_features = self.v_o_convolution(o2_features, v1_features, v_o_adj)
            elif has_c_node:
                v2_features = self.v_c_convolution(c2_features, v1_features, v_c_adj)
            else:
                v2_features = v1_features

            # Layer 4: (V, C, O) - P convolution
            p_features = self.pooling(v2_features, c2_features, o2_features)
            if has_p_node:
                p_features = self.final_convolution(p1_features, p_features)

            # Layer 5: Classifier
            res = self.classifier(p_features)
            # predicted_class = torch.argmax(res).item()

            output.append(res)
            # print(res)
        output = torch.stack(output)

        return output

    def get_p_weights(self):
        w1 = self.p_embedding.get_weight()
        w2 = self.final_convolution.fc_A.weight
        w3 = self.final_convolution.agg.weight
        w4 = self.final_convolution.sum.get_weight()
        w5 = self.classifier.get_weight()

        w_combined = w1
        for w in [w2, w3, w4, w5]:
            w_combined = torch.mm(w, w_combined)
        return w_combined

    def get_attn_scores(self):
        return self.pooling.attn_A.attn_scores