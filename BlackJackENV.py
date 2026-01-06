from BlackJack import Deck

deck = Deck() # Initialize a deck of cards

class BJENV:
    def __init__(self):
        self.win = 1
        self.lose = -1
        self.draw = 0
        self.bust = -2 # bust penalty

        self.reset()
        
    def reset(self):
        self.playerHand = [drawCard(), drawCard()]
        self.dealerHand = [drawCard()]
        return self.getState()

    def getState(self):
        player_value = getHandValue(self.playerHand)
        dealer_card = self.dealerHand[0]
        # Convert dealer card to numeric value for neural network
        if dealer_card == "A":
            dealer_value = 11
        elif dealer_card in ["J", "Q", "K"]:
            dealer_value = 10
        else:
            dealer_value = dealer_card
        return [player_value, dealer_value]
    
    def step(self,action):
        if action == 1: #hit
            self.playerHand.append(drawCard())

            if getHandValue(self.playerHand) > 21:
                return self.getState(), self.bust, True #bust
            
            return self.getState(), self.draw, False
        
        while(getHandValue(self.dealerHand) < 17):
            self.dealerHand.append(drawCard())

        playerValue = getHandValue(self.playerHand)
        dealerValue = getHandValue(self.dealerHand)

        if dealerValue > 21 or playerValue > dealerValue:
            return self.getState(), self.win, True #win
        elif playerValue < dealerValue:
            return self.getState(), self.lose, True #lose
        else:
            return self.getState(), self.draw, True #draw

def drawCard():
    return deck.hit()

def getHandValue(hand):
    value = 0

    for card in hand:
        if card in ["A"]:
            value += 11
        elif card in ["J","Q","K"]:
            value += 10
        else:
            value += card

    return value

def describe():
    print("BlackJack Environment:")
    print("- Player can 'Hit' (1) or 'Stand' (0).")
    print("- Rewards: +1 for win, 0 for draw, -1 for lose/bust.")
    print("- Rewards can be modified in the BJENV class.")
    print("- State: [Player's hand value, Dealer's visible card value].")
    print("- Game ends when player stands or busts.")
    print("- Dealer hits until reaching at least 17.")
    print("run run.py to train agents in this environment.")

if __name__ == "__main__":
    describe()
