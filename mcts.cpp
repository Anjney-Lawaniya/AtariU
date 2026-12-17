// MCTS
#include <vector>
#include <utility>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h> 
#include <pybind11/functional.h>

namespace py = pybind11;
using namespace std;
typedef uint8_t int8;
typedef uint16_t int16;
const pair<int, int> dirs[] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
const int ITERATIONS = 50;
const float Cpuct = 2.0;    // Predictor + Upper Confidence Bound for a Tree
int BOARD_SIZE = 13;

void setBoardSize(int size){
    BOARD_SIZE = size;
}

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

void refreshTheBoards(vector<int8>& boardTmp,
                        vector<int8>& board,
                        vector<int8>& lastLastBoardTmp,
                        const vector<int8>& lastLastBoard){
    boardTmp = board;
    lastLastBoardTmp = lastLastBoard;
}

float getScore(Node* child, int N_parent){
    // PUCT = Q + U
    //      = (W / N) + Cpuct*P*(sqrt(Nparent)/(1 + Nchild))
    float Q, U;
    float W = child->W, P = child->P;
    int N = child->N;

    if(N == 0) Q = 0.0f;
    else { Q = -(W / static_cast<float>(N)); }

    U = Cpuct * P * (sqrt(N_parent) / (1 + N));

    return Q + U;
}

bool KORuleFaultTmp(const vector<int8>& lastLastBoard, vector<int8>& boardTmp, int row, int col, bool flag){     // check for fault, if fault found, return true, else false;
    
    vector<int8> tmp(BOARD_SIZE * BOARD_SIZE);
    for(int i = 0; i<BOARD_SIZE * BOARD_SIZE; i++){
        tmp[i] = boardTmp[i];
    }

    tmp[row*BOARD_SIZE + col] = (flag ? 1 : 2);
    int currentStone = (flag ? 1 : 2);
    // Now in 4 dirs check for different group and count it's freedom, if freedom comes out to be zero, remove all those stones
    for(auto d: dirs){
        int newRow = row + d.first, newCol = col + d.second;
        if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
        int newInd = newRow*BOARD_SIZE + newCol;
        if(tmp[newInd] != currentStone && tmp[newInd] != 0){
            vector<int> vis(BOARD_SIZE * BOARD_SIZE);
            vector<int> freedomCnt(BOARD_SIZE * BOARD_SIZE);

            int freedom = 0;

            vector<int> stack(BOARD_SIZE * BOARD_SIZE * 4);
            int stackTop = -1;
            stack[++stackTop] = newRow*BOARD_SIZE + newCol;
            while(stackTop != -1){
                int index = stack[stackTop]; stackTop--;
                if(vis[index])continue;
                vis[index] = 1;
                int r = index / BOARD_SIZE, c = index % BOARD_SIZE;
                for(auto d: dirs){
                    int nr = r + d.first, nc = c + d.second;
                    // if out of bounds, throw out
                    if(nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE)continue;
                    int ind = nr*BOARD_SIZE + nc;
                    // if zero, count as freedom and move on
                    if(tmp[ind] == 0 && freedomCnt[ind] == 0){freedom++; freedomCnt[ind] = 1;}
                    // if same color push
                    if(tmp[ind] == tmp[index]){stack[++stackTop] = nr * BOARD_SIZE + nc; continue;}
                    // if different color, ignore
                }
                // freedomCnt.clear();
            }
            if(!freedom){
                for(int i = 0; i<BOARD_SIZE * BOARD_SIZE; i++){
                    if(vis[i])tmp[i] = 0;
                }
            }
        }
    }
    
    for(int i =0 ; i<BOARD_SIZE * BOARD_SIZE; i++){
        if(lastLastBoard[i] != tmp[i])return false;  // Fault can't exist due to inequality
    }

    return true;
}

int freedomCountAndTraverseTmp(vector<int8>& boardTmp, int row, int col, bool removeAllVisited){
    
    vector<int> vis(BOARD_SIZE * BOARD_SIZE);
    vector<int> freedomCnt(BOARD_SIZE * BOARD_SIZE);

    int freedom = 0;

    vector<int> stack(BOARD_SIZE * BOARD_SIZE * 4);
    int stackTop = -1;
    stack[++stackTop] = row * BOARD_SIZE + col;
    while(stackTop != -1){
        int index = stack[stackTop]; stackTop--;
        if(vis[index])continue;
        vis[index] = 1;
        int r = index / BOARD_SIZE, c = index % BOARD_SIZE;
        for(auto d: dirs){
            int newRow = r + d.first, newCol = c + d.second;
            // if out of bounds, throw out
            if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
            int ind = newRow*BOARD_SIZE + newCol;
            // if zero, count as freedom and move on
            if(boardTmp[ind] == 0 && freedomCnt[ind] == 0){freedom++; freedomCnt[ind] = 1;}
            // if same color push
            if(boardTmp[ind] == boardTmp[index]){stack[++stackTop] = newRow * BOARD_SIZE + newCol; continue;}
            // if different color, ignore
        }
        // freedomCnt.clear();
    }
    if(!freedom && removeAllVisited){
        for(int i = 0; i<BOARD_SIZE * BOARD_SIZE; i++){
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
        if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
        int newInd = newRow*BOARD_SIZE + newCol;
        if(boardTmp[newInd] != currentStone && boardTmp[newInd] != 0){
            int f = freedomCountAndTraverseTmp(boardTmp, newRow, newCol, placeActually);
            wasCaptured = wasCaptured || (f <= 0);
        }
    }


    return wasCaptured;
}

bool placeStoneTmp(const vector<int8>& lastLastBoard, vector<int8>& boardTmp, int row, int col, bool flag, bool placeActually){
    
    if(row < 0 || col < 0)return false;
    int ind = row*BOARD_SIZE + col;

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
    for(int row = 0; row < BOARD_SIZE; row++){
        for(int col = 0; col < BOARD_SIZE; col++){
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
    if(row < 0 || col < 0 || row >= BOARD_SIZE || col >= BOARD_SIZE)return ;
    int ind = row*BOARD_SIZE + col;
    bool tmp = placeStoneTmp(lastLastBoard, boardTmp, row, col, color == 1 ? true: false, true);
}

void split_and_append(vector<int8>& board_local,
                        vector<int8>& return_vector,
                        int curr_color,
                        int index){
    // index*BOARD_SIZE*BOARD_SIZE + row*BOARD_SIZE + col;
    // X -> 2 * index
    // Y -> 2 * index + 1
    for(int i = 0; i<BOARD_SIZE; i++){
        for(int j = 0; j<BOARD_SIZE; j++){
            if(board_local[i * BOARD_SIZE + j] == 0)continue;
            if(board_local[i * BOARD_SIZE + j] == curr_color){
                return_vector[(2 * index) * BOARD_SIZE * BOARD_SIZE + i * BOARD_SIZE + j] = 1;
            }
            else{
                return_vector[(2 * index + 1) * BOARD_SIZE * BOARD_SIZE + i * BOARD_SIZE + j] = 1;
            }
        }
    }
}

vector<int8> build_historical_vector(Node* currNode,
                                    vector<vector<int>>& historical_moves_actual){
    // If at a node, this function builds the classic 17-board vector so that it can be passed into the NN
    vector<int8> return_vector(BOARD_SIZE*BOARD_SIZE*17, 0);
    vector<vector<int>> moves;
    int curr_color = currNode->color;

    Node* walker = currNode;
    while(walker && walker->parent){
        int move_row = walker->moveCoordinates.first;
        int move_col = walker->moveCoordinates.second;
        int move_color = walker->parent->color;
        if(move_row != -2 && move_col != -2){
            moves.push_back({move_row, move_col, move_color});
        }
        walker = walker->parent;
    }

    for(int idx = static_cast<int>(historical_moves_actual.size()) - 1; idx >= 0; idx--){
        if(historical_moves_actual[idx][0] == -2 || historical_moves_actual[idx][1] == -2) continue;
        moves.push_back(historical_moves_actual[idx]);
    }


    vector<int8> board_local(BOARD_SIZE * BOARD_SIZE, 0), lastLastBoard_local(BOARD_SIZE * BOARD_SIZE, 0);
    while(moves.size()){
        int move_row = moves.back()[0],
            move_col = moves.back()[1],
            color = moves.back()[2];
        vector<int8> lastBoard = board_local;
        // cout << "  -> Applying move: (" << move_row << ", " << move_col << ") Color: " << color << endl;
        if(move_row >=0 && move_col >= 0 && move_row < BOARD_SIZE && move_col < BOARD_SIZE)
            applyMove(lastLastBoard_local, board_local, {move_row, move_col}, color);
        // cout << "  -> applyMove survived!" << endl;
        lastLastBoard_local = lastBoard;

        if(moves.size() <= 8){
            split_and_append(board_local, return_vector, curr_color, moves.size() - 1);
        }
        // cout << "  -> split_and_append survived!" << endl;
        moves.pop_back();
    }
    for(int i = 0; i<BOARD_SIZE; i++){
        for(int j = 0; j<BOARD_SIZE; j++){
            return_vector[16 * BOARD_SIZE * BOARD_SIZE + i * BOARD_SIZE + j] = curr_color;
        }
    }

    return return_vector;
}

tuple<pair<int, int>, vector<float>, vector<int>> runMCTS(
    vector<int8> board,
    int aiColor,
    const vector<int8>& lastLastBoard,
    vector<vector<int>>& historical_moves_actual,
    function<pair<vector<float>, float>(vector<int8>, int)> networkPredict,
    bool allow_resign = false,
    bool add_noise = false
){
    // seed for dritchlet noise
    static mt19937 rng(random_device{}());

    vector<int8> boardTmp = board;
    vector<int8> lastLastBoardTmp = lastLastBoard;
    vector<int8> lastBoardTmp;
    BOARD_SIZE = static_cast<int>(round(sqrt(static_cast<double>(board.size()))));

    // Only one philosophy, trust the NN
    Node* root = new Node(NULL, aiColor, 0, make_pair(-2, -2));

    vector<int> child_visits(BOARD_SIZE * BOARD_SIZE + 1, 0);       // Storing and returning visits of all valid children of the root node for RL

    for(int i = 0; i<ITERATIONS; i++){
        Node* currNode = root;
        refreshTheBoards(boardTmp, board, lastLastBoardTmp, lastLastBoard);

        while(currNode->children.size()){
            Node* next = NULL;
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
            if(next->moveCoordinates.first < 0
                || next->moveCoordinates.second < 0
                || next->moveCoordinates.first >= BOARD_SIZE
                || next->moveCoordinates.second >= BOARD_SIZE)continue;

            lastBoardTmp = boardTmp;
            applyMove(lastLastBoardTmp, boardTmp, next->moveCoordinates, parentColor);
            lastLastBoardTmp = lastBoardTmp;
        }

        // Once outside the above loop, you are on a leaf node with no children
        currNode = spawnLegalChildren(lastLastBoardTmp, currNode, boardTmp);
        // cout<<"Children Spawned"<<endl;
        // NN outputs
        vector<int8> historical_vector = build_historical_vector(currNode, historical_moves_actual);
        // cout<<"Historical Vector Built"<<endl;
        pair<vector<float>, float> NN_OUTPUTS;
        try {
            // cout<<"Sent to network predict"<<endl;
            NN_OUTPUTS = networkPredict(historical_vector, BOARD_SIZE);
            // cout<<"Received from network predict"<<endl;
        } catch (const std::exception& e) {
            cout << "\n[C++ FATAL ERROR] Pybind11 Exception: " << e.what() << endl;
            vector<float> puct_scores(BOARD_SIZE*BOARD_SIZE + 1, 0);
            delete root;
            return make_tuple(make_pair(-1, -1), puct_scores, child_visits);
            // return {-1, -1};
        }
        auto policy_vector = NN_OUTPUTS.first;
        float value_head_from_NN = NN_OUTPUTS.second;

        // Prior assignemnt to children
        float prior_sum = 0.0f;
        for(auto child: currNode->children){
            if(child->moveCoordinates.first == -1 && child->moveCoordinates.second == -1){
                child->P = policy_vector.back();
                prior_sum += child->P;
                continue;
            }
            if(child->moveCoordinates.first < 0 || child->moveCoordinates.second < 0){
                child->P = 0.0;
                continue;
            }
            if(child->moveCoordinates.first >= BOARD_SIZE || child->moveCoordinates.second >= BOARD_SIZE){
                continue;
            }
            child->P = policy_vector[child->moveCoordinates.first * BOARD_SIZE + child->moveCoordinates.second];
            prior_sum += child->P;
        }

        int numChildren = static_cast<int>(currNode->children.size());
        if (prior_sum > 1e-12f) {
            for (auto child : currNode->children) {
                child->P /= prior_sum;
            }
        } else if (numChildren > 0) {
            float uniformP = 1.0f / static_cast<float>(numChildren);
            for (auto child : currNode->children) {
                child->P = uniformP;
            }
        }

        // 2. Blend Root Dirichlet Noise (training only: 75% prior + 25% Dir(alpha))
        if (add_noise && currNode == root && numChildren > 0) {
            float alpha = (BOARD_SIZE <= 9) ? 0.15f : (BOARD_SIZE <= 13 ? 0.07f : 0.03f);
            gamma_distribution<float> gammaDist(alpha, 1.0f);
            vector<float> noise(numChildren, 0.0f);
            float noiseSum = 0.0f;
            for (int k = 0; k < numChildren; k++) {
                noise[k] = gammaDist(rng);
                noiseSum += noise[k];
            }
            for (int k = 0; k < numChildren; k++) {
                float d = (noiseSum > 1e-12f) ? (noise[k] / noiseSum) : (1.0f / static_cast<float>(numChildren));
                currNode->children[k]->P = 0.75f * currNode->children[k]->P + 0.25f * d;
            }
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
    vector<float> puct_scores(BOARD_SIZE*BOARD_SIZE + 1, 0);
    float visits = 0;
    for(auto child: root->children){
        if(child->moveCoordinates.first == -1 && child->moveCoordinates.second == -1){
            puct_scores[BOARD_SIZE * BOARD_SIZE] = child->P;
            child_visits[BOARD_SIZE * BOARD_SIZE] = child->N;
        }
        else{
            if(!(child->moveCoordinates.first == -2 || child->moveCoordinates.second == -2 || child->moveCoordinates.first >= BOARD_SIZE || child->moveCoordinates.second >= BOARD_SIZE)){
                puct_scores[child->moveCoordinates.first * BOARD_SIZE + child->moveCoordinates.second] = child->P;
                child_visits[child->moveCoordinates.first * BOARD_SIZE + child->moveCoordinates.second] = child->N;
            }
        }
        if(child->N > visits){
            visits = child->N;
            moveAI = child->moveCoordinates;
        }
    }

    // Resignation Move
    if (allow_resign && root->N > 0 && (root->W / static_cast<float>(root->N)) < -0.95f) {
        moveAI = make_pair(-3, -3);
    }
    
    delete root;


    // return {moveAI, puct_scores};
    return make_tuple(moveAI, puct_scores, child_visits);
}

PYBIND11_MODULE(mcts, m, py::mod_gil_not_used()) {
    m.doc() = "pybind11 mcts plugin"; // optional module docstring
    
    m.def("setBoardSize", &setBoardSize);
    m.def("runMCTS", &runMCTS, "A function to build a tree using PUCT formula to spit most optimal move",
    py::arg("board"), py::arg("AI_Color"),
    py::arg("lastLastBoard"),
    py::arg("historical_moves"),
    py::arg("predictor_function"),
    py::arg("allow_resign") = false,
    py::arg("add_noise") = false);
}