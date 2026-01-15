def is_valid(board, row, col, num):
    # 檢查行
    for i in range(9):
        if board[row][i] == num:
            return False
    # 檢查列
    for i in range(9):
        if board[i][col] == num:
            return False
    # 檢查 3x3 九宮格
    start_row, start_col = 3 * (row // 3), 3 * (col // 3)
    for i in range(3):
        for j in range(3):
            if board[start_row + i][start_col + j] == num:
                return False
    return True

def solve_sudoku(board):
    """
    使用回溯法 (Backtracking) 解數獨
    board: 9x9 的串列 (List of Lists)
    """
    for row in range(9):
        for col in range(9):
            if board[row][col] == 0:  # 找到空格
                for num in range(1, 10):  # 嘗試填入 1-9
                    if is_valid(board, row, col, num):
                        board[row][col] = num
                        if solve_sudoku(board):
                            return True
                        board[row][col] = 0  # 回溯
                return False
    return True