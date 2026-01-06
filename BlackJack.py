import random as rdm

class Deck:
    def __init__(self):
        self.totalcards = 52
        self.cards = ["A",2,3,4,5,6,7,8,9,10,"J","Q","K"] * 4
        
        self.shuffle()

    def shuffle(self):
        rdm.shuffle(self.cards)

    def hit(self):
        if(self.totalcards == 0):
            self.reset()
        self.totalcards -= 1
        return self.cards.pop()
    
    def reset(self):
        self.totalcards = 52
        self.cards = ["A",2,3,4,5,6,7,8,9,10,"J","Q","K"] * 4
        self.shuffle()

def describe():
    print("-BlackJack Deck Module")
    print(" Contains the Deck class to manage a deck of cards for BlackJack.")
    print(" Provides methods to shuffle the deck, draw cards, and reset the deck.")
    print(" Each card is represented by its rank: 'A' for Ace, 'J' for Jack, 'Q' for Queen, 'K' for King, and numbers 2-10 for numbered cards.")

if __name__ == "__main__":
    describe()

