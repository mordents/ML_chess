from chess import pgn 

def load_pgn(file_path):
    games = []
    with open(file_path,'r') as pgn_file:
        while True:
            game = pgn.read_game(pgn_file)