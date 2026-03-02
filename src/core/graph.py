from src.core.constant import *
import networkx as nx
import matplotlib.pyplot as plt

class Node:

    def __init__(self, type, name, id, features=None):
        self.type = type
        self.name = name
        self.id = id
    #   variable_features: [lower_bound, upper_bound, variable_type, objective_coefficient]
    #   constraint_features: [lower_bound, upper_bound, direction]
    #   operator_features: [operator_type, operator_coef]
        self.features = features

class Edge:
    def __init__(self, nodes, features):
        self.id = id
        self.nodes = nodes
        self.features = features

class MINLPGraph:

    def __init__(self):
        self.nvar = 0
        self.ncons = 0
        self.nope = 0
        self.nodes = []
        self.edges = []
        self.mat = None
        self.node_map_id = {}
        self.layout = LayoutType.MULTIPARTITE

        for v in NodeType:
            self.node_map_id[v] = {}

    def addNode(self, node):
        self.nodes.append(node)
        self.node_map_id[node.type][node.name] = '-'.join([str(node.type.value), str(node.id)])

    def addEdge(self, edge):
        self.edges.append(edge)

    def print(self):
        for node in self.nodes:
            if node.type == NodeType.VARIABLE:
                print("{} {}: [{}, {}] with objective coefficient {}".format(node.type, node.id, node.features[0],
                                                                             node.features[1], node.features[2]))
            elif node.type == NodeType.CONSTRAINT:
                print("{} {}: [{}, {}] with direction {}".format(node.type, node.id, node.features[0],
                                                                             node.features[1], node.features[2]))
            else:
                if '$' in node.name:
                    otype = OperatorType(int(node.name.split('$')[0].strip('O')))
                    ocoef = float(node.name.split('$')[1])
                    print("{} {}: {} with base {}".format(node.type, node.id, otype, ocoef))
                else:
                    otype = OperatorType(int(node.name.strip('O')))
                    print("{} {}: {}".format(node.type, node.id, otype))

    def kill(self):
        for n in self.nodes:
            del n
        for e in self.edges:
            del e
        del self.node_map_id

    def plot(self):
        # Create a directed or undirected graph
        G = nx.Graph()

        colorMap = {}
        shiftMap = {}
        colors = ["red", "blue", "green"]
        shifts = [0, self.nvar, self.nvar+self.ncons]
        for nt in NodeType:
            colorMap[nt] = colors[nt.value-1]
            shiftMap[nt] = shifts[nt.value-1]

        if self.layout == LayoutType.SPRING:
            for node in self.nodes:
                G.add_node(shiftMap[node.type] + node.id, color=colorMap[node.type], size = 100)

            for edge in self.edges:
                types = [NodeType(int(en.split('-')[0])) for en in edge.nodes]
                ids = [int(en.split('-')[1]) for en in edge.nodes]
                # print("edge {}-{}".format(shiftMap[types[0]] + ids[0], shiftMap[types[1]] + ids[1]))
                G.add_edge(shiftMap[types[0]] + ids[0], shiftMap[types[1]] + ids[1], color='black', weight=1)

            # Extract node and edge attributes
            node_colors = [G.nodes[node]['color'] for node in G.nodes]
            node_sizes = [G.nodes[node]['size'] for node in G.nodes]
            edge_colors = [G.edges[edge]['color'] for edge in G.edges]
            edge_weights = [G.edges[edge]['weight'] for edge in G.edges]

            # Get positions for the nodes
            pos = nx.spring_layout(G)  # Layout for a more aesthetic graph

            # Draw nodes
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes)

            # Draw edges
            nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_weights)

            # Draw labels
            nx.draw_networkx_labels(G, pos)

        elif self.layout == LayoutType.MULTIPARTITE:
            # Create three sets of nodes (for a tripartite graph) and add the nodes to graph
            nodesets = {}
            for nt in NodeType:
                nodesets[nt] = [n.name for n in self.nodes if n.type == nt]
                G.add_nodes_from(nodesets[nt], bipartite=nt.value-1)

            # Add edges between the sets (tripartite structure)
            shifts = [0, self.nvar, self.nvar + self.ncons]

            edges = [(self.nodes[shifts[int(e.nodes[0].split('-')[0])-1] + int(e.nodes[0].split('-')[1])].name,
                      self.nodes[shifts[int(e.nodes[1].split('-')[0])-1] + int(e.nodes[1].split('-')[1])].name) for e in self.edges]
            G.add_edges_from(edges)

            # Create positions for the nodes based on bipartite layout
            height = 1.0*max(len(nodesets[NodeType.VARIABLE]), len(nodesets[NodeType.CONSTRAINT]), len(nodesets[NodeType.OPERATOR]))
            pos = {**{n: (2, i*height/len(nodesets[NodeType.VARIABLE])) for i, n in enumerate(nodesets[NodeType.VARIABLE])},
                   **{n: (1, i*height/len(nodesets[NodeType.CONSTRAINT])) for i, n in enumerate(nodesets[NodeType.CONSTRAINT])},
                   **{n: (3, i*height/len(nodesets[NodeType.OPERATOR])) for i, n in enumerate(nodesets[NodeType.OPERATOR])}}

            # Draw the graph with custom positions and colors for each set
            nx.draw(G, pos, with_labels=False,
                    node_color=['red'] * len(nodesets[NodeType.VARIABLE]) + ['green'] * len(nodesets[NodeType.CONSTRAINT]) + ['blue'] * len(nodesets[NodeType.OPERATOR]), node_size=len(self.nodes))

            # Draw labels separately and adjust their position
            labels = {n: n for n in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels, font_size=12, verticalalignment='bottom', horizontalalignment='center')

        # Show the plot
        plt.show()

