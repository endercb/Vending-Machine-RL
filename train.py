import numpy as np
from env import VendingMachineEnv
import time

def train_agent(episodes=50000):
    env = VendingMachineEnv()
    
    # 5 ürün x 11 stok durumu (0-10 arası) için Q-Table boyutu
    q_table = np.zeros((11, 11, 11, 11, 11, 2))
    
    # Hiperparametreler: Gamma'yı gelecekteki cezaları öngörmesi için 0.90 seçtim.
    alpha = 0.1
    gamma = 0.90
    epsilon = 1.0
    epsilon_decay = 0.9999 # Keşif oranını yavaşça düşürerek sömürüye geçiyoruz
    min_epsilon = 0.01

    print("Eğitim süreci başladı...")
    start_time = time.time()

    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            # ÖNEMLİ: State space çok geniş olduğu için ürünleri sıralayarak simetriden faydalandım.
            # Bu sayede model [1,0,0,0,0] ile [0,0,0,0,1] durumunun aynı olduğunu anlıyor.
            sorted_state = tuple(sorted(state, reverse=True))
            
            # Epsilon-greedy ile aksiyon seçimi
            if np.random.uniform(0, 1) < epsilon:
                action = np.random.randint(0, 2)
            else:
                action = np.argmax(q_table[sorted_state])

            next_state, reward, done = env.step(action)
            total_reward += reward
            
            sorted_next_state = tuple(sorted(next_state, reverse=True))
            
            # Bellman denklemi ile güncelleme yapıyoruz
            old_value = q_table[sorted_state][action]
            next_max = np.max(q_table[sorted_next_state])
            
            new_value = old_value + alpha * (reward + gamma * next_max - old_value)
            q_table[sorted_state][action] = new_value
            
            state = next_state
            
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        if (episode + 1) % 5000 == 0:
            print(f"Episode: {episode + 1} | Alınan Ödül: {total_reward} | Epsilon: {epsilon:.4f}")

    print(f"Eğitim {time.time() - start_time:.2f} saniyede bitti.")
    np.save('q_table.npy', q_table)
    print("Eğitilen model kaydedildi.")

if __name__ == "__main__":
    train_agent()
