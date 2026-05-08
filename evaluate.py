import numpy as np
from env import VendingMachineEnv

def evaluate_agent(episodes=100):
    env = VendingMachineEnv()
    try:
        q_table = np.load('q_table.npy')
    except:
        print("HATA: q_table.npy dosyası bulunamadı, önce modeli eğitin.")
        return

    total_rewards = []
    total_restocks = []

    for episode in range(episodes):
        state = env.reset()
        done = False
        episode_reward = 0
        restock_count = 0
        
        while not done:
            # Test sırasında sadece en iyi kararları (exploitation) uyguluyoruz
            sorted_state = tuple(sorted(state, reverse=True))
            action = np.argmax(q_table[sorted_state])
            
            if action == 1:
                restock_count += 1
                
            next_state, reward, done = env.step(action)
            episode_reward += reward
            state = next_state
            
        total_rewards.append(episode_reward)
        total_restocks.append(restock_count)

    print(f"100 Bölüm Sonucu | Ort. Kar: {np.mean(total_rewards):.2f} | Ort. Yenileme: {np.mean(total_restocks):.2f}")

    # Örnek bir gün gün akışı izleyelim
    print("\n--- ÖRNEK TUR İNCELEMESİ ---")
    state = env.reset()
    done = False
    step = 0
    empty_days = 0

    while not done:
        step += 1
        sorted_state = tuple(sorted(state, reverse=True))
        action = np.argmax(q_table[sorted_state])
        
        if action == 1:
            print(f"Gün {step:2d}: Lojistik çağrıldı. Stoklar: {state}")
            
        # Hiç ürün kalmayan günleri sayalım
        if any(s == 0 for s in state) and action == 0:
             empty_days += 1
             
        next_state, _, done = env.step(action)
        state = next_state

    print(f"\nToplamda {empty_days} gün raf boş bekledi.")

if __name__ == "__main__":
    evaluate_agent()
