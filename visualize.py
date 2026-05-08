import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from env import VendingMachineEnv

matplotlib.use('Agg')

def create_gif():
    env = VendingMachineEnv()
    try:
        q_table = np.load('q_table.npy')
    except:
        print("Q-Table bulunamadı.")
        return

    state = env.reset()
    states, actions = [state], []
    
    # 40 günlük bir simülasyonu kaydediyoruz
    for _ in range(40):
        sorted_state = tuple(sorted(state, reverse=True))
        action = np.argmax(q_table[sorted_state])
        actions.append(action)
        state, _, _ = env.step(action)
        states.append(state)
        
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ['Ürün 1', 'Ürün 2', 'Ürün 3', 'Ürün 4', 'Ürün 5']
    
    def update(i):
        ax.clear()
        # Yenileme yapıldığı gün arka planı yeşil yaparak vurguladım
        if i > 0 and actions[i-1] == 1:
            fig.patch.set_facecolor('#d4efdf')
            ax.set_title(f"Gün {i}: Yenileme Yapıldı", fontweight='bold')
        else:
            fig.patch.set_facecolor('white')
            ax.set_title(f"Gün {i}: Satış Süreci")
            
        bars = ax.bar(labels, states[i], color=['#3498db','#e74c3c','#2ecc71','#f1c40f','#9b59b6'])
        ax.set_ylim(0, 11)
        ax.set_ylabel('Stok Seviyesi')
        
        # Stok sayılarını barın üzerine yazdır
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.1, f'{int(height)}', ha='center')
        
        # Kritik stok seviyesini kırmızı ile gösteriyorum
        for j, val in enumerate(states[i]):
            if val <= 3:
                bars[j].set_color('red')

    ani = animation.FuncAnimation(fig, update, frames=len(states), interval=600)
    ani.save('otomat_simulasyon.gif', writer='pillow')
    print("Simülasyon GIF olarak kaydedildi.")

if __name__ == '__main__':
    create_gif()
