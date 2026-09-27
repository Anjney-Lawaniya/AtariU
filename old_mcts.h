// MCTS
# include <bits/stdc++.h>
using namespace std;
typedef uint8_t int8;
typedef uint16_t int16;
const int8 BOARD_SIZE = 9;
float KOMI = 7.5;
extern int8 board[BOARD_SIZE * BOARD_SIZE];
extern int8 lastLastBoard[BOARD_SIZE * BOARD_SIZE];
extern const pair<int, int> dirs[4];
const int ITERATIONS = 1000;
const float C = 2;
int8_t boardTmp[BOARD_SIZE*BOARD_SIZE];       // a temp playground that will be used for rollouts
pair<int, int> moveAI = {-1, -1};

struct Node{
    int score;
    int visits;
    Node* parent = NULL;
    vector<Node*> children;
    pair<int, int> moveCoordiantes;     // move played to land at this node
    int color;                  // 1 for black, 2 for white
    Node(Node* pr, int c){
        score = 0;
        visits = 0;
        parent = pr;
        color = c;
    }
};

void refreshTheBoard(){
    for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
        boardTmp[i] = board[i];
    }
}

float getScore(Node* child, int parentVisits){
    // UCBS(Si) = wi/ni + C * sqrt(lnN / ni)

    return ((float)child->score)/(float)child->visits + C * sqrt(log(parentVisits) / child->visits);
}

bool KORuleFaultTmp(int row, int col, bool flag){     // check for fault, if fault found, return true, else false;
    int8 tmp[BOARD_SIZE*BOARD_SIZE];
    for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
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
            int vis[BOARD_SIZE * BOARD_SIZE]; memset(vis, 0, sizeof(vis));
            int freedomCnt[BOARD_SIZE * BOARD_SIZE]; memset(freedomCnt, 0, sizeof(freedomCnt));

            int freedom = 0;

            int stack[BOARD_SIZE * BOARD_SIZE * 4];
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
    
    for(int i =0 ; i<BOARD_SIZE*BOARD_SIZE; i++){
        if(lastLastBoard[i] != tmp[i])return false;  // Fault can't exist due to inequality
    }

    return true;
}

int freedomCountAndTraverseTmp(int row, int col, bool removeAllVisited){

    int vis[BOARD_SIZE * BOARD_SIZE]; memset(vis, 0, sizeof(vis));
    int freedomCnt[BOARD_SIZE * BOARD_SIZE]; memset(freedomCnt, 0, sizeof(freedomCnt));

    int freedom = 0;

    int stack[BOARD_SIZE * BOARD_SIZE * 4];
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

bool checkForGroupRemovalTmp(int row, int col, bool flag, bool placeActually){
    int currentStone = (flag ? 1 : 2);
    int wasCaptured = false;
    // Now in 4 dirs check for different group and count it's freedom, if freedom comes out to be zero, remove all those stones
    for(auto d: dirs){
        int newRow = row + d.first, newCol = col + d.second;
        if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
        int newInd = newRow*BOARD_SIZE + newCol;
        if(boardTmp[newInd] != currentStone && boardTmp[newInd] != 0){
            int f = freedomCountAndTraverseTmp(newRow, newCol, placeActually);
            wasCaptured |= (f == -1);
        }
    }


    return wasCaptured;
}

bool placeStoneTmp(int row, int col, bool flag, bool placeActually){
    if(row < 0 || col < 0)return false;
    int ind = row*BOARD_SIZE + col;

    // Already Stone Present
    if(boardTmp[ind] != 0){return false;}

    
    // Freedom Check
    boardTmp[ind] = (flag ? 1 : 2);
    int freedom = freedomCountAndTraverseTmp(row, col, false);
    bool wasCaptured = checkForGroupRemovalTmp(row, col, flag, placeActually);
    if(freedom == 0 && !wasCaptured){
        boardTmp[ind] = 0;
        return false;
    }

    // Then check for KO - rule
    if(KORuleFaultTmp(row, col, flag)){boardTmp[ind] = 0; return false;}

    if(!placeActually){
        boardTmp[ind] = 0;
    }

    return true;
}

Node* spawnLegalChildren(Node* node){
    // run a loop of N*N to see if you're troubled or not
    for(int row = 0; row < BOARD_SIZE; row++){
        for(int col = 0; col < BOARD_SIZE; col++){
            bool makeMoveTmp = placeStoneTmp(row, col, (node->color == 1 ? true : false), false);     // here don't place, just check if you can place or not.
            
            if(makeMoveTmp){
                int color = (node->color == 1 ? 2 : 1);
                Node* newnode = new Node(node, color);
                newnode->moveCoordiantes = make_pair(row, col);
                node->children.push_back(newnode);
            }
        }
    }
    int color = (node->color == 1 ? 2 : 1);
    Node* newnode = new Node(node, color);
    newnode->moveCoordiantes = make_pair(-1, -1);           // a 'pass' move is always legal
    node->children.push_back(newnode);
    return node;
}

void freeTheTree(Node* root){
    for(auto child: root->children){
        freeTheTree(child);
    }
    delete root;
}

void applyMove(pair<int, int> p, int color){
    int row = p.first, col = p.second;
    int ind = row*BOARD_SIZE + col;
    bool tmp = placeStoneTmp(row, col, color == 1 ? true: false, true);
}

int calculateWinnerTmp(){
    float black = 0, white = KOMI;
    // steps
    // find an empty spot
    // apply breadth first search, just keep track of how many nodes in the block before the search ends
    // keep two variables to see if black has been hit and same for white
    // if both variables are hit, give point to none, else give to deserved. That's it
    int vis[BOARD_SIZE*BOARD_SIZE]; memset(vis, 0, sizeof(vis));
    for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
        if(!(!vis[i] && boardTmp[i] == 0)){continue;}
        // apply BFS
        bool whiteTouch = false, blackTouch = false;
        queue<int> q;
        q.push(i);
        float terrritorySize = 0;
        while(q.size()){
            int trg = q.front(); q.pop();
            if(vis[trg])continue;
            vis[trg] = 1; terrritorySize++;
            int r = trg/BOARD_SIZE, c = trg%BOARD_SIZE;
            for(auto d: dirs){
                int newRow = r + d.first, newCol = c + d.second;
                if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
                int ind = newRow*BOARD_SIZE + newCol;
                if(boardTmp[ind] == 1){blackTouch = true; continue;}
                if(boardTmp[ind] == 2){whiteTouch = true; continue;}
                q.push(ind);
            }
        }
        if(blackTouch && whiteTouch)continue;
        if(blackTouch){black += terrritorySize; continue;}
        if(whiteTouch){white += terrritorySize; continue;}
    }

    if(black > white){return 1;}
    else{return 2;}
}

int simulateRollout(int color){
    bool currFlag = (color == 1 ? true : false);
    int moveCounter = 0;
    // Each children of this node symoblises that there is a possibility to make a move from this place.
    // Each children has coordinates associated with it that imply the move which must be made to arrive at that position
    while(1){
        if(moveCounter > 150)break;
        int legalMoves[BOARD_SIZE*BOARD_SIZE];
        int legalMovesIndex = 0;
        for(int r = 0; r <  BOARD_SIZE; r++){
            for(int c = 0; c < BOARD_SIZE; c++){
                if(placeStoneTmp(r, c, currFlag, false)){
                    legalMovesIndex++;
                    legalMoves[legalMovesIndex - 1] = r * BOARD_SIZE + c;
                }
            }
        }


        if(legalMovesIndex == 0)break;

        int random_ind = rand()%legalMovesIndex;
        int legalIndex = legalMoves[random_ind];
        int row = legalIndex/BOARD_SIZE, col = legalIndex%BOARD_SIZE;
        bool tmp = placeStoneTmp(row, col, currFlag, true);
        currFlag = 1 - currFlag;
        moveCounter++;
    }
    
    int winner = calculateWinnerTmp();

    return winner;

}

void runMCTS(int color){
    Node* root = new Node(NULL, color);     // our AI always plays White for now

    cout<<"\nBOT THINKING......\n";
    for(int i = 0; i<ITERATIONS; i++){
        Node* currNode = root;
        refreshTheBoard();

        // Step 1:  Selection
        while(currNode->children.size()){       // Once you exit this loop, you are on a leaf node
            float mx = 0;
            Node* next = currNode;
            for(auto child: currNode->children){
                if(child->visits == 0){next = child; break;}
                float childScore = getScore(child, currNode->visits);
                if(childScore > mx){mx = childScore; next = child;}
            }
            currNode = next;
            int parentColor = (next->color == 1 ? 2 : 1);
            if(next->moveCoordiantes == make_pair(-1, -1))continue;
            applyMove(next->moveCoordiantes, parentColor);
        }
        bool isATwoPass = false;
        if(currNode->moveCoordiantes == make_pair(-1, -1) && currNode->parent && currNode->parent->moveCoordiantes == make_pair(-1, -1))isATwoPass=true;

        int winner;
        if(!isATwoPass){
            // Step 2: Exploration
            currNode = spawnLegalChildren(currNode);
        }
        else{
            // Step 3: Simulation (Rollout)
            winner = simulateRollout(currNode->color);
        }

        
        // Step 4: Backpropagation
        while(currNode){
            currNode->visits++;
            if(currNode->color == winner){currNode->score++;}
            currNode = currNode->parent;
        }
    }
    // now among all the children of the root, return the largest one
    int mx = -1;
    int r, c;
    if(!root->children.size()){
        moveAI = make_pair(-1, -1);
        freeTheTree(root);
        return ;
    }
    for(auto it: root->children){
        if(it->visits > mx){
            mx = it->visits;
            r = it->moveCoordiantes.first;
            c = it->moveCoordiantes.second;
        }
    }
    moveAI = make_pair(r, c);
    freeTheTree(root);
}