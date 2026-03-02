from src.core.argparser import *
from src.gcn.utils import *
import os

def loadLibData(lib, graph_raw_path=None):
    """
    Loads the graph data for MINLP datasets.

    Args:
        lib: Library name (e.g., 'demo', 'allnlp', 'allminlp')
        graph_raw_path: Path to raw .graph files. If None, uses ~/testlibs/Testlibs/modelgraph/{lib}/
    """
    if graph_raw_path is not None:
        folder_path = graph_raw_path
    else:
        home_path = os.path.expanduser("~")
        folder_path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, lib)
    config.lib = lib
    config.data_path = "data/graph"
    print(folder_path)
    for root, dirs, files in os.walk(folder_path):
        k = 0
        allt0 = time.time()
        print(">>> Start parsing all model in lib {}".format(lib))
        checkpoints = {int((a) / 100.0 * len(files)): a for a in range(0, 100, 1)}
        checkpoints[1] = 0
        checkpoints[len(files)] = 100
        for file in files:
            print("    Parsing file {}: {}".format(k, file))
            if k in checkpoints.keys():
                print(">>> Progress {}%, running for {} sec".format(checkpoints[k], round(time.time() - allt0), 2))
            try:
                t0 = time.time()
                if True or not isPickleFileExist(config, file.replace('.', '_')):
                    G = parse(folder_path + file)
                    if len(G.edges) > 1E6 or len(G.node_map_id[NodeType.VARIABLE])*len(G.node_map_id[NodeType.CONSTRAINT]) > 1E8:
                        print("    Memory consuming model {}: {} - {} variables, {} constraints, {} operators, {} edges"
                              .format(k, file, len(G.node_map_id[NodeType.VARIABLE]),
                                      len(G.node_map_id[NodeType.CONSTRAINT]), len(G.node_map_id[NodeType.OPERATOR]),
                                      len(G.edges)))
                    else:
                        input = translateGraphToInput(G)
                        pickleDump(config, input, file.replace('.', '_'))
                    G.kill()
                    del G
                t = time.time() - t0
                if t >= 10:
                    print("    Time consuming model {}: {} - {} sec".format(k, file, t))
            except:
                print(">>> Found error while parsing {}/{}".format(lib, file))
            k += 1
    print(">>> Finish parsing all models in lib {}".format(lib))

if config.graph_raw_path is not None:
    loadLibData(config.lib, config.graph_raw_path)
else:
    loadLibData("sample")
    loadLibData("allnlp")
    loadLibData("allminlp")
