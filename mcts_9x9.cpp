// MCTS
#include <vector>
#include <utility>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <functional>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h> 
#include <pybind11/functional.h>

namespace py = pybind11;
using namespace std;
typedef uint8_t int8;
typedef uint16_t int16;
const pair<int, int> dirs[] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
const int ITERATIONS = 1000;
const float Cpuct = 2.0;    // Predictor + Upper Confidence Bound for a Tree


struct Node{
    float P;  // The probability with which this node was preferred over others
    float W;  // The total running score, essentially the value returned to this node from the leaf
    int N;  // Number of visits
    float Q;  // (W / N)

    Node* parent = NULL;
    vector<Node*> children;
    pair<int, int> moveCoordinates;
    int color;                  // 1 for black, 2 for white
    
    Node(Node* pr, int c, float prior, pair<int, int> move){
        W = 0;
        N = 0;
        P = prior;
        Q = 0;
        parent = pr;
        color = c;
        moveCoordinates = move;
    }

    ~Node(){
        for (Node* child : children) {
            delete child;
        }
    }
};

void refreshTheBoard(vector<int8>& boardTmp, vector<int8>& board){
    boardTmp = board;
}

float getScore(Node* child, int N_parent){
    // PUCT = Q + U
    //      = (W / N) + Cpuct*P*(sqrt(Nparent)/(1 + Nchild))
    float Q, U;
    float W = child->W, P = child->P;
    int N = child->N;

    if(N == 0)Q = 0;
    else{Q = W / N;}

    U = Cpuct * P * (sqrt(N_parent) / (1 + N));

    return Q + U;
}

bool KORuleFaultTmp(const vector<int8>& lastLastBoard, vector<int8>& boardTmp, int row, int col, bool flag){     // check for fault, if fault found, return true, else false;
    
    int8 tmp[81];
    for(int i = 0; i<81; i++){
        tmp[i] = boardTmp[i];
    }

    tmp[row*9 + col] = (flag ? 1 : 2);
    int currentStone = (flag ? 1 : 2);
    // Now in 4 dirs check for different group and count it's freedom, if freedom comes out to be zero, remove all those stones
    for(auto d: dirs){
        int newRow = row + d.first, newCol = col + d.second;
        if(newRow < 0 || newRow >= 9 || newCol < 0 || newCol >= 9)continue;
        int newInd = newRow*9 + newCol;
        if(tmp[newInd] != currentStone && tmp[newInd] != 0){
            int vis[9 * 9]; memset(vis, 0, sizeof(vis));
            int freedomCnt[9 * 9]; memset(freedomCnt, 0, sizeof(freedomCnt));

            int freedom = 0;

            int stack[9 * 9 * 4];
            int stackTop = -1;
            stack[++stackTop] = newRow*9 + newCol;
            while(stackTop != -1){
                int index = stack[stackTop]; stackTop--;
                if(vis[index])continue;
                vis[index] = 1;
                int r = index / 9, c = index % 9;
                for(auto d: dirs){
                    int nr = r + d.first, nc = c + d.second;
                    // if out of bounds, throw out
                    if(nr < 0 || nr >= 9 || nc < 0 || nc >= 9)continue;
                    int ind = nr*9 + nc;
                    // if zero, count as freedom and move on
                    if(tmp[ind] == 0 && freedomCnt[ind] == 0){freedom++; freedomCnt[ind] = 1;}
                    // if same color push
                    if(tmp[ind] == tmp[index]){stack[++stackTop] = nr * 9 + nc; continue;}
                    // if different color, ignore
                }
                // freedomCnt.clear();
            }
            if(!freedom){
                for(int i = 0; i<9 * 9; i++){
                    if(vis[i])tmp[i] = 0;
                }
            }
        }
    }
    
    for(int i =0 ; i<9*9; i++){
        if(lastLastBoard[i] != tmp[i])return false;  // Fault can't exist due to inequality
    }

    return true;
}

int freedomCountAndTraverseTmp(vector<int8>& boardTmp, int row, int col, bool removeAllVisited){
    
    int vis[9 * 9]; memset(vis, 0, sizeof(vis));
    int freedomCnt[9 * 9]; memset(freedomCnt, 0, sizeof(freedomCnt));

    int freedom = 0;

    int stack[9 * 9 * 4];
    int stackTop = -1;
    stack[++stackTop] = row * 9 + col;
    while(stackTop != -1){
        int index = stack[stackTop]; stackTop--;
        if(vis[index])continue;
        vis[index] = 1;
        int r = index / 9, c = index % 9;
        for(auto d: dirs){
            int newRow = r + d.first, newCol = c + d.second;
            // if out of bounds, throw out
            if(newRow < 0 || newRow >= 9 || newCol < 0 || newCol >= 9)continue;
            int ind = newRow*9 + newCol;
            // if zero, count as freedom and move on
            if(boardTmp[ind] == 0 && freedomCnt[ind] == 0){freedom++; freedomCnt[ind] = 1;}
            // if same color push
            if(boardTmp[ind] == boardTmp[index]){stack[++stackTop] = newRow * 9 + newCol; continue;}
            // if different color, ignore
        }
        // freedomCnt.clear();
    }
    if(!freedom && removeAllVisited){
        for(int i = 0; i<9 * 9; i++){
            if(vis[i])boardTmp[i] = 0;
        }
        return -1;      // -1 implies capturing occured
    }
    return freedom;
}

bool checkForGroupRemovalTmp(vector<int8>& boardTmp, int row, int col, bool flag, bool placeActually){
    
    int currentStone = (flag ? 1 : 2);
    int wasCaptured = false;
    // Now in 4 dirs check for different group and count it's freedom, if freedom comes out to be zero, remove all those stones
    for(auto d: dirs){
        int newRow = row + d.first, newCol = col + d.second;
        if(newRow < 0 || newRow >= 9 || newCol < 0 || newCol >= 9)continue;
        int newInd = newRow*9 + newCol;
        if(boardTmp[newInd] != currentStone && boardTmp[newInd] != 0){
            int f = freedomCountAndTraverseTmp(boardTmp, newRow, newCol, placeActually);
            wasCaptured |= (f == -1);
        }
    }


    return wasCaptured;
}

bool placeStoneTmp(const vector<int8>& lastLastBoard, vector<int8>& boardTmp, int row, int col, bool flag, bool placeActually){
    
    if(row < 0 || col < 0)return false;
    int ind = row*9 + col;

    // Already Stone Present
    if(boardTmp[ind] != 0){return false;}

    
    // Freedom Check
    boardTmp[ind] = (flag ? 1 : 2);
    int freedom = freedomCountAndTraverseTmp(boardTmp, row, col, false);
    bool wasCaptured = checkForGroupRemovalTmp(boardTmp, row, col, flag, placeActually);
    if(freedom == 0 && !wasCaptured){
        boardTmp[ind] = 0;
        return false;
    }

    // Then check for KO - rule
    if(KORuleFaultTmp(lastLastBoard, boardTmp, row, col, flag)){boardTmp[ind] = 0; return false;}

    if(!placeActually){
        boardTmp[ind] = 0;
    }

    return true;
}

Node* spawnLegalChildren(const vector<int8>& lastLastBoard, Node* node, vector<int8>& boardTmp){
    
    // run a loop of N*N to see if you're troubled or not
    for(int row = 0; row < 9; row++){
        for(int col = 0; col < 9; col++){
            bool makeMoveTmp = placeStoneTmp(lastLastBoard, boardTmp, row, col, (node->color == 1 ? true : false), false);     // here don't place, just check if you can place or not.
            
            if(makeMoveTmp){
                int color = (node->color == 1 ? 2 : 1);
                Node* newnode = new Node(node, color, 0, {row, col});
                node->children.push_back(newnode);
            }
        }
    }
    int color = (node->color == 1 ? 2 : 1);
    Node* newnode = new Node(node, color, 0, {-2, -2});
    newnode->moveCoordinates = make_pair(-1, -1);
    node->children.push_back(newnode);
    return node;
}

void applyMove(const vector<int8>& lastLastBoard, vector<int8>& boardTmp, pair<int, int> p, int color){
    
    int row = p.first, col = p.second;
    int ind = row*9 + col;
    bool tmp = placeStoneTmp(lastLastBoard, boardTmp, row, col, color == 1 ? true: false, true);
}

pair<int, int> runMCTS(
    vector<int8> board,
    int aiColor,
    const vector<int8>& lastLastBoard,
    function<pair<vector<float>, float>(vector<int8>)> networkPredict
){
    
    vector<int8> boardTmp = board;

    // Only one philosophy, trust the NN
    Node* root = new Node(NULL, aiColor, 0, make_pair(-2, -2));

    for(int i = 0; i<ITERATIONS; i++){
        Node* currNode = root;
        refreshTheBoard(boardTmp, board);

        while(currNode->children.size()){
            Node* next = nullptr;
            float bestScore = -INFINITY;
            for(auto child: currNode->children){
                float childScore = getScore(child, currNode->N);
                if(childScore > bestScore){
                    bestScore = childScore;
                    next = child;
                }
            }
            currNode = next;
            int parentColor = (next->color == 1 ? 2 : 1);
            if(next->moveCoordinates == make_pair(-1, -1))continue;
            applyMove(lastLastBoard, boardTmp, next->moveCoordinates, parentColor);
        }

        // Once outside the above loop, you are on a leaf node with no children
        currNode = spawnLegalChildren(lastLastBoard, currNode, boardTmp);

        // NN outputs
        auto NN_OUTPUTS = networkPredict(boardTmp);
        auto policy_vector = NN_OUTPUTS.first;
        float value_head_from_NN = NN_OUTPUTS.second;

        // Prior assignemnt to children
        for(auto child: currNode->children){
            if(child->moveCoordinates.first == -1 && child->moveCoordinates.second == -1){
                child->P = policy_vector.back();
                continue;
            }
            child->P = policy_vector[child->moveCoordinates.first * 9 + child->moveCoordinates.second];
        }

        // Backpropagation
        while(currNode){
            currNode->N++;
            currNode->W += value_head_from_NN;
            value_head_from_NN *= -1;
            currNode = currNode->parent;
        }
    }
    pair<int, int> moveAI = {-1, -1};
    float visits = 0;
    for(auto child: root->children){
        if(child->N > visits){
            visits = child->N;
            moveAI = child->moveCoordinates;
        }
    }
    
    delete root;


    return moveAI;
}

PYBIND11_MODULE(mcts_9x9, m, py::mod_gil_not_used()) {
    m.doc() = "pybind11 mctc_9x9 plugin"; // optional module docstring

    m.def("runMCTS_9x9", &runMCTS, "A function build a tree using PUCT formula to spit most optimal move",
    py::arg("board"), py::arg("AI_Color"), py::arg("lastLastBoard"), py::arg("predictor_function"));
}