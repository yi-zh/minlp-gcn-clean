from src.core.graph import *

def parse(model_file, doPlot = False):

    graph = MINLPGraph()
    nVar = 0
    nCons = 0
    nOpe = 0
    with open(model_file, 'r') as file:
        stage = None
        inCons = False
        consName = None
        for line in file:
            if line.startswith('#'):
                continue
            sline = line.strip().split(' ')
            sline = [s for s in sline if s != '']
            if len(sline) == 0:
                continue
            if sline[0] in [p.value for p in ParserStage]:
                stage = ParserStage(sline[0])
                continue
            if stage is None:
                continue;
            if stage == ParserStage.VAR:
                if len(sline) < 5:
                    continue
                name = sline[0]
                lc = parseBound(sline[1], SideType.LOWER)
                uc = parseBound(sline[2], SideType.UPPER)
                vtype = VariableType(int(sline[3]))
                objc = float(sline[4])
                node = Node(NodeType.VARIABLE, name, nVar, [lc, uc, vtype, objc])
                graph.addNode(node)
                nVar += 1
            elif stage == ParserStage.CONS:
                if not inCons:
                    if len(sline) < 4:
                        continue
                    inCons = True
                    consName = sline[0]
                    sense = SenseType(int(sline[1]))
                    lc = parseBound(sline[2], SideType.LOWER)
                    uc = parseBound(sline[3], SideType.UPPER)
                    node = Node(NodeType.CONSTRAINT, consName, nCons, [lc, uc, sense])
                    graph.addNode(node)
                    nCons += 1
                else:
                    if len(sline) < 2:
                        continue
                    varName = sline[0]
                    edge = Edge([graph.node_map_id[NodeType.VARIABLE][varName], graph.node_map_id[NodeType.CONSTRAINT][consName]], [float(sline[1])])
                    graph.addEdge(edge)
                    if len(sline) > 2:
                        inCons = False
            elif stage == ParserStage.OPERA:
                if len(sline) < 3:
                    continue
                varName = sline[0]
                opeName = sline[1]
                # Edge features are necessary to denote numerator and denominator in a ratio term
                isRatio = False
                for i in range(len(sline)):
                    if i == 0:
                        continue
                    if sline[i].startswith('O'):
                        newOpeName = '-'.join([opeName, str(nOpe)])
                        if opeName.__contains__('$'):
                            node = Node(NodeType.OPERATOR, newOpeName, nOpe,
                                        features=[int(opeName.split('$')[0].strip('O')), float(opeName.split('$')[1])])
                        else:
                            node = Node(NodeType.OPERATOR, newOpeName, nOpe, features=[int(opeName.strip('O')), 0.0])
                        nOpe += 1
                        graph.addNode(node)
                        if opeName.endswith(str(OperatorType.DIVIDE.value)):
                            isRatio = True
                        edge = Edge([graph.node_map_id[NodeType.VARIABLE][varName], graph.node_map_id[NodeType.OPERATOR][newOpeName]], [1.0])
                        graph.addEdge(edge)
                    else:
                        if '$' in sline[i]:
                            name = sline[i].split('$')[0]
                            c = float(sline[i].split('$')[1])
                        else:
                            name = sline[i]
                            if isRatio:
                                if i < len(sline)-1:
                                    c = 1.0 # numerator
                                else:
                                    c = -1.0  # denominator
                            else:
                                c = 1.0
                        edge = Edge([graph.node_map_id[NodeType.OPERATOR][newOpeName], graph.node_map_id[NodeType.VARIABLE][name]], [c])
                        graph.addEdge(edge)
    graph.nvar = nVar
    graph.ncons = nCons
    graph.nope = nOpe
    if doPlot:
        graph.plot()
    return graph

def parseBound(str_bound, side=None):
    if str_bound == 'N' and side is not None:
        if side == SideType.LOWER:
            return -INFTY
        elif side == SideType.UPPER:
            return INFTY
        else:
            print("Error: Invalid argument in parseBound!")
            return float(str_bound)
    else:
        return float(str_bound)
