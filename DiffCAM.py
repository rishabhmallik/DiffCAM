import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import torch
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.cm as cm
from matplotlib.lines import Line2D

# Load MNIST images and load them in a torch tensor
def load_mnist_images(file_path):
    with open(file_path, 'rb') as f:
        # Read the magic number and number of images
        magic_number = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        num_rows = int.from_bytes(f.read(4), 'big')
        num_cols = int.from_bytes(f.read(4), 'big')

        # Read the image data
        images = []
        for _ in range(num_images):
            image_data = f.read(num_rows * num_cols)
            image_array = np.frombuffer(image_data, dtype=np.uint8).reshape((num_rows, num_cols))
            images.append(image_array)

    return np.array(images)

file_path = '/Data/pgi-14/mallik/MNIST/MNIST/raw'
mnist_images = load_mnist_images(file_path + '/train-images-idx3-ubyte')
mnist_images = torch.tensor(mnist_images, dtype=torch.float32) / 255.
mnist_images = mnist_images.unsqueeze(1)  # Add channel dimension
mnist_labels = torch.tensor(np.frombuffer(open(file_path + '/train-labels-idx1-ubyte', 'rb').read()[8:], dtype=np.uint8), dtype=torch.long)
print(mnist_images.shape)  # Should be (60000, 1, 28, 28)
print(mnist_labels.shape)  # Should be (60000,)

mnist_test_images = load_mnist_images(file_path + '/t10k-images-idx3-ubyte')
mnist_test_images = torch.tensor(mnist_test_images, dtype=torch.float32) / 255.
mnist_test_images = mnist_test_images.unsqueeze(1)  # Add channel dimension
mnist_test_labels = torch.tensor(np.frombuffer(open(file_path + '/t10k-labels-idx1-ubyte', 'rb').read()[8:], dtype=np.uint8), dtype=torch.long)
print(mnist_test_images.shape)  # Should be (10000, 1, 28, 28)
print(mnist_test_labels.shape)  # Should be (10000,)

np.random.seed(2)
X = mnist_images.view(-1, 28*28).numpy()[:6000]  # Use only first 6000 for speed
y = mnist_labels.numpy()[:6000].astype(str)  # Convert labels to strings for easier handling

'''
# Make each digit class have similar patterns
alpha = 1
for digit in range(10):
    indices = np.where(y == str(digit))[0]
    base_pattern = X
    for idx in indices:
        X[idx] = alpha*base_pattern + (1-alpha)*np.random.rand(784)
'''
print(f"Dataset shape: {X.shape}")
print(f"Labels shape: {y.shape}")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def compute_weights(memory_matrix, query, temperature):
    """
    Compute attention weights based on L1 distance with numerical stability.
    """
    distances = np.linalg.norm(memory_matrix - query, axis=1, ord=1)
    # Add small epsilon for numerical stability
    weights = np.exp(-temperature * distances)
    print("Weights before normalization:", weights)
    weights = weights / (np.sum(weights))
    #print("Weights after normalization:", weights)
    #print(1/0)
    # Handle NaN/inf
    if np.any(np.isnan(weights)) or np.any(np.isinf(weights)):
        weights = np.ones(len(weights)) / len(weights)
    
    return weights

def compute_similarity(memory_matrix, query):
    """
    Compute cosine similarity between query and each memory slot.
    """
    # Normalize vectors
    query_norm = query / (np.linalg.norm(query) + 1e-8)
    memory_norm = memory_matrix / (np.linalg.norm(memory_matrix, axis=1, keepdims=True) + 1e-8)
    
    # Cosine similarity
    similarities = np.dot(memory_norm, query_norm)
    similarities = np.clip(similarities, -1, 1)  # Ensure valid range
    return similarities

# ============================================================================
# EXPERIMENT 1: Random MNIST Images with Gradient Trajectory
# ============================================================================
print("\n" + "="*70)
print("EXPERIMENT 1: Random MNIST Images with Gradient Trajectory")
print("="*70)

# Parameters
d = 784
n_memories = 10
eta = 0.1
alpha = 0.1  # Reduced for stability
n_queries = 10
epochs = 100

# clipped normal initialization to prevent large initial values
C_init = np.random.rand(n_memories, d)/2

C = C_init.copy()

queries = np.zeros((n_queries, d))
for digit in range(10):
    indices = np.where(y == str(digit))
    queries[digit] = X[indices[0][0]]  # Take the first image of each digit as a query

#random_indices = np.random.choice(len(X), n_queries, replace=False)
#queries = X[random_indices]

# Storage
C_trajectory = [C.copy()]

t = 0
for epoch in range(epochs):
    for q_idx, query in enumerate(queries):
    
        # Compute weights
        w = compute_weights(C, query, alpha)
        
        # Update memories
        C_new = C.copy()
        for i in range(n_memories):
            
            C_new[i] = C[i] + eta * w[i] * (query - C[i])
            print("Difference norm:", np.linalg.norm(eta * w[i] * (query - C[i])))
        C = C_new
        #print(w, np.sum(w))
        #print(1/0)
        # Check for NaN
        if np.any(np.isnan(C)):
            print(f"    Warning: NaN detected at t={t}, resetting...")
            C = np.random.randn(n_memories, d)
            C = (1 + np.clip(C, -1, 1))/2
        
        C_trajectory.append(C.copy())
        t += 1

C_trajectory = np.array(C_trajectory)
print(f"  Total timesteps: {t}")

# Check for NaN in trajectory
if np.any(np.isnan(C_trajectory)):
    print("  Warning: NaN in trajectory, cleaning...")
    C_trajectory = np.nan_to_num(C_trajectory, nan=0.0)

# PCA and visualization
print("  Generating PCA trajectory plot...")
fig, ax = plt.subplots(1, 1, figsize=(14, 10))

# Perform PCA
T = C_trajectory.shape[0]
all_points = C_trajectory.reshape(-1, d)
pca = PCA(n_components=2)
pca.fit(C_init)
all_points_2d = pca.transform(all_points)
all_points_2d = all_points_2d.reshape(T, n_memories, 2)
queries_2d = pca.transform(queries)


# Create custom colormap
colors_gradient = LinearSegmentedColormap.from_list("", ["blue", "red"])

# Plot trajectories
for i in range(n_memories):
    trajectory = all_points_2d[:, i, :]
    
    # Plot with gradient
    for j in range(len(trajectory) - 1):
        color = colors_gradient(j / (len(trajectory) - 1))
        ax.plot(trajectory[j:j+2, 0], trajectory[j:j+2, 1], '-', 
                color=color, alpha=0.6, linewidth=2)
    
    # Mark start and end
    ax.scatter(trajectory[0, 0], trajectory[0, 1], 
               color='blue', s=150, marker='o', edgecolor='black', 
               linewidth=2, zorder=10)
    ax.scatter(trajectory[-1, 0], trajectory[-1, 1], 
               color='red', s=100, marker='o', edgecolor='black', 
               linewidth=2, zorder=10)
    '''
    ax.text(trajectory[-1, 0] + 0.05, trajectory[-1, 1], 
            f' M{i}', 
            fontsize=12, 
            fontweight='bold', 
            color='black',
            zorder=15)
    '''
# Or if you want all queries as one color:
ax.scatter(queries_2d[:, 0], queries_2d[:, 1], 
            s=300, 
          color='green',  # Or 'orange', 'gold', etc.
          marker='*', 
          alpha=0.5,
          edgecolors='black',
          linewidths=2,
          zorder=15,
          label='Queries')
for i in range(n_queries):
    ax.text(queries_2d[i, 0] + 0.05, queries_2d[i, 1], 
            f'{i}', 
            fontsize=12, 
            fontweight='bold', 
            color='black',
            zorder=15)

ax.set_xlabel('PC1', fontsize=14)
ax.set_ylabel('PC2', fontsize=14)
ax.set_title(f'Memory Trajectories on {n_queries} MNIST digit image Queries\n(Blue=Early, Red=Recent)', 
             fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
           markersize=10, markeredgecolor='black', label='Start'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
           markersize=10, markeredgecolor='black', label='End'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='green', 
           markersize=15, markeredgecolor='black', label='Queries')
]
ax.legend(handles=legend_elements, fontsize=11)

plt.tight_layout()
plt.savefig('exp1_mnist_gradient_trajectory.png', dpi=150, bbox_inches='tight')
plt.close()

print("  Saved: exp1_mnist_gradient_trajectory.png")

# ============================================================================
# EXPERIMENT 2 (MODIFIED): Cyclic Training with Retrieval Accuracy
# ============================================================================
print("\n" + "="*70)
print("EXPERIMENT 2 (MODIFIED): Cyclic Training with Retrieval Accuracy")
print("="*70)

# Parameters
n_memories = 10
eta = 0.1
alpha = 0.1
epochs_per_query = 100  # Number of complete cycles through all queries

# Initialize memory matrix
np.random.seed(2)
C = np.random.rand(n_memories, d)/2

# Storage
C_trajectory = []
retrieval_accuracy = []  # Shape: (epochs_per_query, n_queries)

t = 0

for q_idx, query in enumerate(queries):
    for epoch in range(epochs_per_query):    
        
        # Compute weights
        w = compute_weights(C, query, alpha)
        
        # Update memories
        C_new = C.copy()
        for i in range(n_memories):
            C_new[i] = C[i] + eta * w[i] * (query - C[i])
            # Optional: print difference norm for debugging
            # print("Difference norm:", np.linalg.norm(eta * w[i] * (query - C[i])))
        
        C = C_new

        t += 1
    
        # After one complete cycle through all queries, evaluate retrieval accuracy
        epoch_accuracies = []
        for q1 in queries:
            # Compute weights for retrieval
            w = compute_weights(C, q1, alpha)
            
            # Retrieve: q' = sum_i (w[i] * C[i])
            q_prime = np.sum(w[:, np.newaxis] * C, axis=0)  # Weighted sum of memories
            
            # Calculate accuracy as Manhattan distance (L1 norm)
            # Lower distance = better accuracy
            distance = np.linalg.norm(q_prime - q1, ord=1)
            
            epoch_accuracies.append(distance)
        
        retrieval_accuracy.append(epoch_accuracies)

retrieval_accuracy = np.array(retrieval_accuracy)  # Shape: (epochs_per_query, n_queries)
print(f"  Training completed. Total timesteps: {t}")
print(f"  Retrieval accuracy shape: {retrieval_accuracy.shape}")
print("  Generating retrieval accuracy plot...")

fig, ax = plt.subplots(1, 1, figsize=(12, 8), facecolor='white')
ax.set_facecolor('white')

colors = plt.cm.tab10(np.arange(10))
epoch_axis = np.arange(1, t + 1)
n_queries = len(queries)

# Plot accuracy curve for each query
for q_idx in range(len(queries)):
    ax.plot(epoch_axis, -retrieval_accuracy[:, q_idx], '-o', 
            color=colors[q_idx], linewidth=2.5, alpha=0.8, 
            markersize=4, label=f'Query {q_idx} (Digit {q_idx})')

for q_idx in range(1, n_queries):  # Don't draw line before first query
    phase_boundary = q_idx * epochs_per_query
    ax.axvline(phase_boundary, color='red', linestyle=':', 
               linewidth=2.5, alpha=0.7, zorder=1)

# Optional: Add shaded regions for each query's training phase
for q_idx in range(n_queries):
    start = q_idx * epochs_per_query
    end = (q_idx + 1) * epochs_per_query
    ax.axvspan(start, end, alpha=0.1, color=colors[q_idx], zorder=0)

# Add text labels for each phase
for q_idx in range(n_queries):
    mid_point = (q_idx * epochs_per_query + (q_idx + 1) * epochs_per_query) / 2
    ax.text(mid_point, ax.get_ylim()[0] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.1, 
            f'Digit {q_idx}', 
            ha='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[q_idx], 
                     alpha=0.5, edgecolor='black'))


ax.set_xlabel('Training steps', fontsize=13)
ax.set_ylabel('- Manhattan Distance (negative Retrieval Error)', fontsize=13)
ax.set_title('Retrieval Accuracy during continual learning of MNIST digits\n(Higher is Better)', 
             fontsize=15, fontweight='bold')
ax.legend(loc='best', fontsize=10, ncol=2)
ax.grid(True, alpha=0.3)

# Invert y-axis if you want (optional - makes "up" = better)
# ax.invert_yaxis()

plt.tight_layout()
plt.savefig('/Data/pgi-14/mallik/exp2_mnist_continual_learning.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

print("  Saved: exp2_mnist_continual_learning.png")

# Print final retrieval errors
print("\n  Final retrieval errors (Manhattan distance):")
for q_idx in range(len(queries)):
    final_error = retrieval_accuracy[-1, q_idx]
    print(f"    Query {q_idx}: {final_error:.4f}")

# ============================================================================
# EXPERIMENT 3: Random MNIST Images with Gradient Trajectory (continual learning version)
# ============================================================================
print("\n" + "="*70)
print("EXPERIMENT 3: Random MNIST Images with Gradient Trajectory (continual learning version)")
print("="*70)
np.random.seed(2)
# Parameters
d = 784
n_memories = 10
eta = 0.1
alpha = 0.1  # Reduced for stability
n_queries = 10
epochs_per_query = 50

# clipped normal initialization to prevent large initial values
C_init = np.random.rand(n_memories, d)/2

C = C_init.copy()

queries = np.zeros((n_queries, d))
for digit in range(10):
    indices = np.where(y == str(digit))
    queries[digit] = X[indices[0][0]]  # Take the first image of each digit as a query

#random_indices = np.random.choice(len(X), n_queries, replace=False)
#queries = X[random_indices]

# Storage
C_trajectory = [C.copy()]

t = 0
for q_idx, query in enumerate(queries):
    for epoch in range(epochs_per_query):
    
        # Compute weights
        w = compute_weights(C, query, alpha)
        
        # Update memories
        C_new = C.copy()
        for i in range(n_memories):
            
            C_new[i] = C[i] + eta * w[i] * (query - C[i])
            print("Difference norm:", np.linalg.norm(eta * w[i] * (query - C[i])))
        C = C_new
        #print(w, np.sum(w))
        #print(1/0)
        # Check for NaN
        if np.any(np.isnan(C)):
            print(f"    Warning: NaN detected at t={t}, resetting...")
            C = np.random.randn(n_memories, d)
            C = (1 + np.clip(C, -1, 1))/2
        
        C_trajectory.append(C.copy())
        t += 1

C_trajectory = np.array(C_trajectory)
print(f"  Total timesteps: {t}")

# Check for NaN in trajectory
if np.any(np.isnan(C_trajectory)):
    print("  Warning: NaN in trajectory, cleaning...")
    C_trajectory = np.nan_to_num(C_trajectory, nan=0.0)

# PCA and visualization
print("  Generating PCA trajectory plot...")
fig, ax = plt.subplots(1, 1, figsize=(14, 10))

# Perform PCA
T = C_trajectory.shape[0]
all_points = C_trajectory.reshape(-1, d)
pca = PCA(n_components=2)
pca.fit(C_init)
all_points_2d = pca.transform(all_points)
all_points_2d = all_points_2d.reshape(T, n_memories, 2)
queries_2d = pca.transform(queries)


# Create custom colormap
colors_gradient = LinearSegmentedColormap.from_list("", ["blue", "red"])

# Plot trajectories
for i in range(n_memories):
    trajectory = all_points_2d[:, i, :]
    
    # Plot with gradient
    for j in range(len(trajectory) - 1):
        color = colors_gradient(j / (len(trajectory) - 1))
        ax.plot(trajectory[j:j+2, 0], trajectory[j:j+2, 1], '-', 
                color=color, alpha=0.6, linewidth=2)
    
    # Mark start and end
    ax.scatter(trajectory[0, 0], trajectory[0, 1], 
               color='blue', s=150, marker='o', edgecolor='black', 
               linewidth=2, zorder=10)
    ax.scatter(trajectory[-1, 0], trajectory[-1, 1], 
               color='red', s=100, marker='o', edgecolor='black', 
               linewidth=2, zorder=10)
    '''
    ax.text(trajectory[-1, 0] + 0.05, trajectory[-1, 1], 
            f' M{i}', 
            fontsize=12, 
            fontweight='bold', 
            color='black',
            zorder=15)
    '''
# Or if you want all queries as one color:
ax.scatter(queries_2d[:, 0], queries_2d[:, 1], 
            s=300, 
          color='green',  # Or 'orange', 'gold', etc.
          marker='*', 
          alpha=0.5,
          edgecolors='black',
          linewidths=2,
          zorder=15,
          label='Queries')
for i in range(n_queries):
    ax.text(queries_2d[i, 0] + 0.05, queries_2d[i, 1], 
            f'{i}', 
            fontsize=12, 
            fontweight='bold', 
            color='black',
            zorder=15)

ax.set_xlabel('PC1', fontsize=14)
ax.set_ylabel('PC2', fontsize=14)
ax.set_title(f'Memory Trajectories on {n_queries} MNIST digit image Queries learned sequentially (continual learning)\n(Blue=Early, Red=Recent)', 
             fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)


legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
           markersize=10, markeredgecolor='black', label='Start'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
           markersize=10, markeredgecolor='black', label='End'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='green', 
           markersize=15, markeredgecolor='black', label='Queries')
]
ax.legend(handles=legend_elements, fontsize=11)

plt.tight_layout()
plt.savefig('exp3_mnist_continual_learning_gradient_trajectory.png', dpi=150, bbox_inches='tight')
plt.close()

print("  Saved: exp3_mnist_continual_learning_gradient_trajectory.png")


