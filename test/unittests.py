import random
import unittest
import torch
import numpy as np

from src.gcn.model import GCNModel


class TestGCNModel(unittest.TestCase):

    def setUp(self):
        self.num_vnode = 3
        self.num_cnode = 5
        self.num_onode = 2
        self.num_vfeatures = 3
        self.num_cfeatures = 2
        self.num_ofeatures = 2
        self.embed_dim = 10
        self.density = 0.1
        self.size = 15

        # Initialize the GCNFinalClassifierLayer with input_dim=4
        self.layer = GCNModel(self.num_vfeatures, self.num_cfeatures, self.num_ofeatures, self.embed_dim, dropout=0.1, num_classes=2)
        # Set a fixed random seed for reproducibility
        torch.manual_seed(0)

    def genrateInput(self):
        inputs = []
        for j in range(self.size):
            features = []
            for i in range(self.num_vnode):
                rn_lb = random.uniform(-1.0, 1.0)
                rn_ub = rn_lb + random.uniform(0.0, 1.0)
                rn_objc = random.uniform(-1.0, 1.0)
                features.append([rn_lb, rn_ub, rn_objc])
            v_features = torch.tensor(features)

            features = []
            for i in range(self.num_cnode):
                rn_rhs = random.uniform(-10.0, 10.0)
                rn_sense = random.randint(1,3)
                features.append([rn_rhs, rn_sense])
            c_features = torch.tensor(features)

            features = []
            rn_opes = random.sample(range(2, 7), 2)
            for i in range(self.num_onode):
                features.append([rn_opes[i], random.uniform(-2.0, 2.0)])
            o_features = torch.tensor(features)

            v_c_adj = self.create_matrix_with_given_density(self.num_vnode, self.num_cnode, self.density, weighted=True)
            v_o_adj = self.create_matrix_with_given_density(self.num_vnode, self.num_onode, self.density, weighted=True)

            input = (v_features, c_features, o_features, v_c_adj, v_o_adj)
            inputs.append(input)

        return inputs

    def create_matrix_with_given_density(self, m, n, density, weighted=False):

        if m <= 0 or n <= 0 or density <= 0.0 or density > 1.0:
            raise ValueError("Invalid input.")

        k = int(density*m*n)
        # Create an empty matrix of zeros
        matrix = torch.zeros((m, n), dtype=torch.float)

        # Flatten the matrix to easily index
        flat_indices = torch.arange(m*n)

        # Randomly select K indices from the flattened matrix
        chosen_indices = np.random.choice(flat_indices.numpy(), k, replace=False)

        # Convert chosen_indices back to 2D indices
        row_indices, col_indices = np.divmod(chosen_indices, n)

        # Set the chosen positions to 1
        if weighted:
            matrix[row_indices, col_indices] = random.uniform(1.0, 10.0)
        else:
            matrix[row_indices, col_indices] = 1.0

        return matrix

    def test_output_shape(self):
        # Test if the output has the correct shape (2,)
        input_features = self.genrateInput()
        output = self.layer(input_features)
        self.assertEqual(output.shape, (self.size,2), "Output shape should be (2,).")

    def test_output_probabilities(self):
        # Test if the output probabilities sum to 1
        input_features = self.genrateInput()
        output = self.layer(input_features)
        self.assertAlmostEqual(output.sum().item(), 1.0*self.size, places=5, msg="Probabilities should sum to 1 for each instance.")

    def test_backpropagation(self):
        # Test if backpropagation works without errors
        input_features = self.genrateInput()
        for i in input_features:
            v_features, c_features, o_features, v_c_adj, v_o_adj = i
            v_features.requires_grad = True
            c_features.requires_grad = True
            o_features.requires_grad = True
        output = self.layer(input_features)
        loss = output.sum()  # Simplified loss for testing
        loss.backward()
        v_features, c_features, o_features, v_c_adj, v_o_adj = input_features[0]
        self.assertIsNotNone(v_features.grad, "Gradients should be calculated.")

    def test_linear_layer_weight_initialization(self):
        # Check if the weights of the classifier layer are initialized
        weights = self.layer.classifier.classifier.weight
        self.assertTrue(weights is not None, "Classifier weights should be initialized.")


if __name__ == '__main__':
    unittest.main()
