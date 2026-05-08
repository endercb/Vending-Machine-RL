import numpy as np

class VendingMachineEnv:
    def __init__(self):
        self.num_products = 5
        self.max_stock = 10
        self.state = np.full(self.num_products, self.max_stock, dtype=int)
        
        # Kar-zarar dengesini lojistik maliyetine göre ayarladım.
        # Ürün başı 10 kar gelirken, kamyonun gelmesi 10 satışa bedel (-100).
        self.profit_per_sale = 10
        self.cost_restock = -100
        self.penalty_empty = -10 # Raf boşken gelen müşteriyi kaçırmanın cezası
        
        self.current_step = 0
        self.max_steps = 100 # Bir simülasyon turu 100 gün sürüyor

    def reset(self):
        # Her yeni eğitim turunda stokları fulluyoruz
        self.state = np.full(self.num_products, self.max_stock, dtype=int)
        self.current_step = 0
        return tuple(self.state)

    def step(self, action):
        reward = 0
        self.current_step += 1
        
        # Action 1: Yenileme çağrısı. Maliyet yüksek ama tüm raflar doluyor.
        if action == 1:
            self.state = np.full(self.num_products, self.max_stock, dtype=int)
            reward += self.cost_restock
        
        # Günlük talebi 0-2 arası rastgele simüle ediyoruz
        demands = np.random.randint(0, 3, size=self.num_products)
        
        for i in range(self.num_products):
            if demands[i] > 0:
                if self.state[i] >= demands[i]:
                    # Stok varsa satışı yap ve karı ekle
                    self.state[i] -= demands[i]
                    reward += demands[i] * self.profit_per_sale
                else:
                    # Stok yetersizse eldekini sat, kalanı için ceza puanı ver
                    sold = self.state[i]
                    unsatisfied = demands[i] - sold
                    
                    self.state[i] = 0
                    
                    reward += sold * self.profit_per_sale
                    reward += unsatisfied * self.penalty_empty

        done = self.current_step >= self.max_steps
        
        return tuple(self.state), reward, done
