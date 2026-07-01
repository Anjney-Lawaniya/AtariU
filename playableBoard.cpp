// 0 -> empty
// 1 -> black
// 2 -> white
// -----------------------
// flag = true: for black
// flag = false: for white
#include <bits/stdc++.h>
# include "old_mcts.h"
using namespace std;
typedef uint8_t int8;
typedef uint16_t int16;
int8 board[BOARD_SIZE*BOARD_SIZE];
int8 lastBoard[BOARD_SIZE*BOARD_SIZE];
int8 lastLastBoard[BOARD_SIZE*BOARD_SIZE];
const pair<int, int> dirs[] = {{1,0}, {-1,0}, {0,1}, {0,-1}};

void print_board_state(){
    cout<<endl;
    for(int i = 0; i<=BOARD_SIZE; i++){
        if(i == 1){for(int k = 0; k<20; k++){cout<<"-";}cout<<endl;}
        for(int j =0 ; j<=BOARD_SIZE; j++){
            if(i == 0 && j == 0){cout<<"  "; continue;}

            if(i == 0){cout<<" "<<(int16)j<<""; continue;}
            if(j == 0){cout<<(int16)i<<(i >= 10 ? "" : " ")<<"| "; continue;}

            int ind = (i-1)*BOARD_SIZE + (j-1);
            cout<<(int16)board[ind]<<" ";
        }
        cout<<endl;
    }
    cout<<endl;
}

void updateLastBoardAsCurrent(){
    for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
        lastLastBoard[i] = lastBoard[i];
        lastBoard[i] = board[i];
    }
}

int freedomCountAndTraverse(int row, int col, bool removeAllVisited){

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
        int r = index/BOARD_SIZE, c = index%BOARD_SIZE;
        for(auto d: dirs){
            int newRow = r + d.first, newCol = c + d.second;
            // if out of bounds, throw out
            if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
            int ind = newRow*BOARD_SIZE + newCol;
            // if zero, count as freedom and move on
            if(board[ind] == 0 && freedomCnt[ind] == 0){freedom++; freedomCnt[ind] = 1;}
            // if same color push
            if(board[ind] == board[index]){stack[++stackTop] = newRow*BOARD_SIZE + newCol; continue;}
            // if different color, ignore
        }
        // freedomCnt.clear();
    }
    if(!freedom && removeAllVisited){
        for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
            if(vis[i])board[i] = 0;
        }
        return -1;      // -1 implies capturing occured
    }
    return freedom;
}

bool KORuleFault(int row, int col, bool flag){     // check for fault, if fault found, return true, else false;
    int8 tmp[BOARD_SIZE*BOARD_SIZE];
    for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
        tmp[i] = board[i];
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
            stack[++stackTop] = newRow * BOARD_SIZE + newCol;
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
                for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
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

bool checkForGroupRemoval(int row, int col, bool flag){
    int currentStone = (flag ? 1 : 2);
    int wasCaptured = false;
    // Now in 4 dirs check for different group and count it's freedom, if freedom comes out to be zero, remove all those stones
    for(auto d: dirs){
        int newRow = row + d.first, newCol = col + d.second;
        if(newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE)continue;
        int newInd = newRow*BOARD_SIZE + newCol;
        if(board[newInd] != currentStone && board[newInd] != 0){
            int f = freedomCountAndTraverse(newRow, newCol, true);
            wasCaptured |= (f == -1);
        }
    }


    return wasCaptured;
}

bool placeStone(int row, int col, bool& flag){
    if(row < 0 || col < 0)return false;
    int ind = row*BOARD_SIZE + col;

    // Already Stone Present
    if(board[ind] != 0){return false;}

    // Then check for KO - rule
    if(KORuleFault(row, col, flag)){
        cout<<"KO rule violation\n";
        return false;
    }


    // Freedom Check
    board[ind] = (flag ? 1 : 2);
    int freedom = freedomCountAndTraverse(row, col, false);
    bool wasCaptured = checkForGroupRemoval(row, col, flag);
    if(freedom == 0){
        board[ind] = 0;

        if(!wasCaptured){
            cout<<"No freedom available\n";
            return false;
        }
    }

    if(wasCaptured){cout<<(flag ? "White" : "Black")<<" stone(s) were captured by "<<(!flag ? "White" : "Black")<<endl;}
    // If all check pass, place the stone
    board[ind] = (flag ? 1 : 2);
    updateLastBoardAsCurrent();
    flag = abs(1-flag);
    return true;
}

int allowHuman(bool isHuman, bool& flag, int& passFlag){
    /**This is the function to switch between Human and AI moves */
    if(isHuman){
        printf("Enter coordinates of the move (spaced)\n Coordinates: ");
        int row, col; cin>>row>>col;
        if(row == -1 && col == -1){
            flag = 1-flag;
            passFlag = 1;
            return 1;
        }
        bool makeMove = placeStone(row-1, col-1, flag);
        if(!makeMove){
            cout<<"Invalid Move. Try again\n";
        }
        passFlag = 0;
        return 1;
    }

    runMCTS(flag ? 1 : 2);
    if(moveAI.first == -1){flag = 1 - flag; passFlag = 1; return 1;}
    bool makeMove = placeStone(moveAI.first, moveAI.second, flag);
    printf("Bot1 played at (%d, %d)\n", moveAI.first + 1 , moveAI.second + 1);

    passFlag = 0;
    return 1;

}

int calculateWinner(){
    float black = 0, white = KOMI;
    // find an empty spot
    // apply breadth first search, just keep track of how many nodes in the block before the search ends
    // keep two variables to see if black has been hit and same for white
    // if both variables are hit, give point to none, else give to deserved. That's it
    int vis[BOARD_SIZE*BOARD_SIZE]; memset(vis, 0, sizeof(vis));
    for(int i = 0; i<BOARD_SIZE*BOARD_SIZE; i++){
        if(!(!vis[i] && board[i] == 0)){continue;}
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
                if(board[ind] == 1){blackTouch = true; continue;}
                if(board[ind] == 2){whiteTouch = true; continue;}
                q.push(ind);
            }
        }
        if(blackTouch && whiteTouch)continue;
        if(blackTouch){black += terrritorySize; continue;}
        if(whiteTouch){white += terrritorySize; continue;}
    }

    cout<<"Black: "<<black<<" | "<<"White: "<<white - 6.5<<" + "<<KOMI<<endl;
    if(black > white){return 1;}
    else{return 2;}
}

int main(){
    memset(board, 0, sizeof(board));
    bool flag = true;          // flag = true, black moves, flag = false, white moves;
    int passFlag = 0;
    int play = 1;
    int prevPass = 0;
    while(1){
        print_board_state();
        cout<<(flag ? "Black" : "White")<<" to move.\n";

        if(flag){       // let user be always black for now
            play = allowHuman(false, flag, passFlag);
            if(passFlag){
                cout<<"Black passes\n";

                if(prevPass){break;}
                else{prevPass = passFlag;}
            }
            else{prevPass = 0;}
        }
        else{
            play = allowHuman(false, flag, passFlag);
            if(passFlag){
                cout<<"White passes\n";

                if(prevPass){break;}
                else{prevPass = passFlag;}
            }
            else{prevPass = 0;}
        }
    }

    int winner = calculateWinner();
    cout<<(winner == 1 ? "BLACK" : "WHITE")<<" won !\n";
}