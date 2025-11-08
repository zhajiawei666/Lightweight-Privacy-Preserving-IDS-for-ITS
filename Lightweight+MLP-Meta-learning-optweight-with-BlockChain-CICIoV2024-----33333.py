import os
import sys
import json
import pandas as pd
import numpy as np
import time
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import trange
import gc
import json
import hashlib
from cryptography.fernet import Fernet
import base64
import seaborn as sns
import matplotlib.pyplot as plt
from rdflib import Graph, URIRef

# 计时
start_time = time.time()


# ** Blockchain Class **
class Blockchain:
    def __init__(self):
        self.chain = []
        self.create_block(prev_hash='0')

    def create_block(self, model_weights=None, prev_hash='0'):
        if model_weights:
            model_weights = base64.b64encode(model_weights).decode('utf-8')

        block = {
            'index': len(self.chain) + 1,
            'model_weights': model_weights,
            'previous_hash': prev_hash
        }
        block_hash = hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()
        block['hash'] = block_hash
        self.chain.append(block)
        return block

    def get_last_block(self):
        return self.chain[-1] if self.chain else None

    def get_latest_model(self):
        if self.chain:
            model_weights_base64 = self.chain[-1]['model_weights']
            return base64.b64decode(model_weights_base64)
        return None


# 生成加密密钥
encryption_key = Fernet.generate_key()
cipher_suite = Fernet(encryption_key)


# ** Encrypt and Decrypt Functions **
def encrypt_weights(weights, encryption_key):
    if isinstance(weights, np.ndarray):
        weights = weights.tolist()

    if isinstance(weights, list):
        weights = [w.tolist() if isinstance(w, np.ndarray) else w for w in weights]

    model_bytes = json.dumps(weights).encode('utf-8')
    encrypted_model = cipher_suite.encrypt(model_bytes)
    return encrypted_model


def decrypt_weights(encrypted_weights, encryption_key):
    decrypted_model = cipher_suite.decrypt(encrypted_weights)
    model_weights = json.loads(decrypted_model.decode('utf-8'))
    return np.array(model_weights)


# 读取 RDF 数据集
print("Loading RDF dataset...")
g = Graph()
g.parse("reduce_CICIoV2024_traffic_three.rdf", format="turtle")
print("RDF dataset loaded.")

# 提取特征和标签
print("Extracting features and labels...")
X, y = [], []
for subj, _, _ in g:
    features = []
    for attr in g.predicates(subj):
        if attr == URIRef("http://example.org/CICIoV2024#hascategory"):
            continue
        value = g.value(subj, attr)
        try:
            float_value = float(value)
            features.append(float_value)
        except (ValueError, TypeError):
            pass
    X.append(features)
    label = str(g.value(subj, URIRef("http://example.org/CICIoV2024#hascategory"))).strip()
    y.append(label)

print("Padding features to uniform length...")
expected_length = max(max(len(features) for features in X), 4)
X = [features + [0] * (expected_length - len(features)) if len(features) < expected_length else features for features in
     X]
X = np.array(X)

# 编码标签
print("Encoding labels...")
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
n_actions = len(label_encoder.classes_)
y_one_hot = tf.keras.utils.to_categorical(y_encoded, num_classes=n_actions)

# 计算类别权重
print("Computing class weights...")
class_weights = compute_class_weight('balanced', classes=np.unique(y_encoded), y=y_encoded)
class_weights_dict = {i: weight for i, weight in enumerate(class_weights)}

# 数据集拆分
print("Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(X, y_one_hot, test_size=0.2, stratify=y_encoded, random_state=42)


def stratified_sampling(X_train, y_train, num_samples=15000):
    unique_labels, counts = np.unique(np.argmax(y_train, axis=1), return_counts=True)
    proportions = counts / sum(counts)

    selected_indices = []
    for label, proportion in zip(unique_labels, proportions):
        label_indices = np.where(np.argmax(y_train, axis=1) == label)[0]
        num_samples_per_class = int(proportion * num_samples)
        sampled_indices = np.random.choice(label_indices, size=min(num_samples_per_class, len(label_indices)),
                                           replace=False)
        selected_indices.extend(sampled_indices)

    return np.array(selected_indices)


def dynamic_noniid_sampling(X_train, y_train, num_samples=15000, num_clients=10, deviation_factor=0.15):
    unique_labels, counts = np.unique(np.argmax(y_train, axis=1), return_counts=True)
    proportions = counts / sum(counts)

    client_indices = {client_id: [] for client_id in range(num_clients)}

    for client_id in range(num_clients):
        client_proportions = proportions + np.random.uniform(-deviation_factor, deviation_factor, len(proportions))
        client_proportions = np.clip(client_proportions, 0, None)
        client_proportions = client_proportions / np.sum(client_proportions)

        for label, proportion in zip(unique_labels, client_proportions):
            label_indices = np.where(np.argmax(y_train, axis=1) == label)[0]

            if len(label_indices) == 0:
                continue

            num_samples_per_client = int(proportion * num_samples)
            sampled_indices = np.random.choice(label_indices, size=min(num_samples_per_client, len(label_indices)),
                                               replace=False)
            client_indices[client_id].extend(sampled_indices)

    client_sampled_indices = {client_id: np.array(indices) for client_id, indices in client_indices.items()}
    return client_sampled_indices


def aggregate_model_weights(local_models, local_accuracies):
    total_accuracy = sum(local_accuracies)
    weighted_new_weights = []

    for i in range(len(local_models[0])):
        weighted_new_weights_i = np.zeros_like(local_models[0][i])
        for j, accuracy in enumerate(local_accuracies):
            weight = accuracy / total_accuracy
            weighted_new_weights_i += local_models[j][i] * weight
        weighted_new_weights.append(weighted_new_weights_i)

    return weighted_new_weights


# ** 修改后的轻量化模型类 **
class LiteHybridAgent:
    def __init__(self, state_size, action_size, teacher_model=None):
        self.state_size = state_size
        self.action_size = action_size
        self.teacher_model = teacher_model

        # 获取教师模型的中间层表示
        if teacher_model is not None:
            self.teacher_hidden_output = Model(
                inputs=teacher_model.input,
                outputs=teacher_model.get_layer(index=-2).output
            )

        self.model = self._build_lightweight_model()
        # 创建中间层模型用于获取隐藏层输出
        self.hidden_layer_model = Model(
            inputs=self.model.input,
            outputs=self.model.get_layer('hidden_output').output
        )

    def _build_lightweight_model(self):
        """修改后的轻量模型结构：128->64的两层Dense网络"""
        input_layer = Input(shape=(self.state_size,))

        # 修改后的网络结构
        x = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(input_layer)
        x = Dropout(0.2)(x)
        hidden_output = Dense(64, activation='relu', name='hidden_output')(x)

        output_layer = Dense(self.action_size, activation='softmax')(hidden_output)

        model = Model(inputs=input_layer, outputs=output_layer)
        model.compile(loss='categorical_crossentropy',
                      optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                      metrics=['accuracy'])
        return model

    def apply_pruning(self, pruning_threshold=0.05):
        """更保守的剪枝策略"""
        for layer in self.model.layers:
            if isinstance(layer, Dense):
                weights, biases = layer.get_weights()
                mask = np.abs(weights) > pruning_threshold
                weights = weights * mask
                layer.set_weights([weights, biases])

    def train_with_distillation(self, X_train, y_train, epochs=15, batch_size=32, temp=5.0, initial_alpha=0.9):
        """改进的知识蒸馏训练方法"""
        if self.teacher_model is None:
            raise ValueError("教师模型必须提供才能进行蒸馏训练")

        # 获取教师模型的软标签和中间层输出
        teacher_probs = self.teacher_model.predict(X_train, verbose=0)
        teacher_hidden = self.teacher_hidden_output.predict(X_train, verbose=0)

        # 转换为TensorFlow张量
        X_train = tf.convert_to_tensor(X_train, dtype=tf.float32)
        y_train = tf.convert_to_tensor(y_train, dtype=tf.float32)
        teacher_probs = tf.convert_to_tensor(teacher_probs, dtype=tf.float32)
        teacher_hidden = tf.convert_to_tensor(teacher_hidden, dtype=tf.float32)

        dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train, teacher_probs, teacher_hidden))
        dataset = dataset.shuffle(buffer_size=1024).batch(batch_size)

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            # 动态调整alpha
            current_alpha = initial_alpha - (initial_alpha - 0.3) * (epoch / max(epochs - 1, 1))

            epoch_loss = 0
            correct = 0
            total_samples = 0

            for X_batch, y_batch, t_batch, t_hidden_batch in dataset:
                with tf.GradientTape() as tape:
                    # 学生模型前向传播
                    student_logits = self.model(X_batch, training=True)
                    student_hidden = self.hidden_layer_model(X_batch)  # 使用专用模型获取中间层输出

                    # 计算各种损失
                    student_loss = tf.reduce_mean(
                        tf.keras.losses.categorical_crossentropy(y_batch, student_logits)
                    )

                    distill_loss = tf.reduce_mean(
                        tf.keras.losses.KLDivergence()(
                            tf.nn.softmax(t_batch / temp),
                            tf.nn.softmax(student_logits / temp)
                        ) * (temp ** 2)
                    )

                    hidden_loss = tf.reduce_mean(tf.square(t_hidden_batch - student_hidden))

                    # 组合损失
                    total_loss = (current_alpha * student_loss +
                                  (1 - current_alpha) * distill_loss +
                                  0.1 * hidden_loss)

                # 计算并应用梯度
                gradients = tape.gradient(total_loss, self.model.trainable_variables)
                self.model.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

                epoch_loss += total_loss.numpy() * len(X_batch)
                correct += tf.reduce_sum(
                    tf.cast(tf.equal(tf.argmax(student_logits, axis=1), tf.argmax(y_batch, axis=1)), tf.float32)
                ).numpy()
                total_samples += len(X_batch)

            # 应用保守剪枝
            self.apply_pruning(pruning_threshold=0.05)

            # 计算准确率
            accuracy = correct / total_samples
            avg_loss = epoch_loss / total_samples
            print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
            print(f"Current alpha: {current_alpha:.2f}, Temperature: {temp:.1f}")

    def quantize_model(self):
        """训练后量化"""
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        quantized_model = converter.convert()
        return quantized_model


# ** 联邦 + Meta-Learning 训练 **
def federated_meta_training(X_train, y_train, num_clients=10, num_iterations=25, use_noniid=False):
    # 先训练一个教师模型用于知识蒸馏
    print("\nTraining teacher model for knowledge distillation...")
    teacher_model = LiteHybridAgent(state_size=expected_length, action_size=n_actions)
    teacher_model.model.fit(X_train, y_train, epochs=15, batch_size=32, verbose=1,
                            class_weight=class_weights_dict)

    # 评估教师模型
    _, teacher_acc = teacher_model.model.evaluate(X_train, y_train, verbose=0)
    print(f"\nTeacher model training accuracy: {teacher_acc:.4f}")

    # 初始化全局模型
    global_model = LiteHybridAgent(state_size=expected_length, action_size=n_actions,
                                   teacher_model=teacher_model.model)
    global_accuracies = []

    # 实例化 Blockchain 对象
    blockchain = Blockchain()

    # 固定迭代次数
    for iteration in range(num_iterations):
        print(f"\nIteration {iteration + 1}/{num_iterations}:")
        local_models = []
        local_accuracies = []

        # 更新全局模型的权重并下发给本地模型
        global_weights = global_model.model.get_weights()

        for client_idx in trange(num_clients, desc="Training local models"):
            # 根据是否选择 Non-IID 模式划分数据集
            if use_noniid:
                client_sampled_indices = dynamic_noniid_sampling(X_train, y_train, num_samples=15000,
                                                                 num_clients=num_clients)
                indices = client_sampled_indices[client_idx]
            else:
                indices = stratified_sampling(X_train, y_train, num_samples=15000)

            X_local, y_local = X_train[indices], y_train[indices]

            # 初始化本地模型
            local_model = LiteHybridAgent(state_size=expected_length, action_size=n_actions,
                                          teacher_model=teacher_model.model)

            # 设置全局权重
            local_model.model.set_weights(global_weights)

            # 训练本地模型（随机选择是否使用蒸馏）
            use_distillation = np.random.choice([True, False], p=[0.8, 0.2])  # 80%概率使用蒸馏
            if use_distillation:
                local_model.train_with_distillation(
                    X_local, y_local,
                    epochs=15,
                    batch_size=32,
                    temp=5.0,  # 更高的温度
                    initial_alpha=0.9  # 初始更依赖真实标签
                )
            else:
                local_model.model.fit(
                    X_local, y_local,
                    epochs=15,
                    batch_size=32,
                    verbose=0,
                    class_weight=class_weights_dict
                )

            # 评估本地模型
            _, accuracy = local_model.model.evaluate(X_local, y_local, verbose=0)
            local_accuracies.append(accuracy)
            local_models.append(local_model.model.get_weights())

        # 聚合模型权重
        weighted_new_weights = aggregate_model_weights(local_models, local_accuracies)

        # 加密并存储到区块链
        encrypted_weights = encrypt_weights(weighted_new_weights, encryption_key)
        blockchain.create_block(model_weights=encrypted_weights)

        # 更新全局模型
        global_model.model.set_weights(weighted_new_weights)

        # 评估全局模型
        y_pred_probs = global_model.model.predict(X_train)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_train_labels = np.argmax(y_train, axis=1)
        accuracy = np.sum(y_pred == y_train_labels) / len(y_train_labels)
        global_accuracies.append(accuracy)
        print(f"\nGlobal model accuracy: {accuracy:.4f} (Teacher: {teacher_acc:.4f})")

        # 显示混淆矩阵
        cm = confusion_matrix(y_train_labels, y_pred)
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=label_encoder.classes_,
                    yticklabels=label_encoder.classes_)
        plt.title(f"Confusion Matrix - Iteration {iteration + 1}")
        plt.xlabel("Predicted Labels")
        plt.ylabel("True Labels")
        plt.show()

        print("\nGlobal Model Classification Report:")
        print(classification_report(
            y_train_labels,
            y_pred,
            target_names=label_encoder.classes_,
            labels=np.unique(y_train_labels)
        ))

    # 训练结束后对全局模型进行量化
    print("\nQuantizing global model...")
    quantized_model = global_model.quantize_model()
    with open('quantized_global_model.tflite', 'wb') as f:
        f.write(quantized_model)
    print("Global model quantized and saved as quantized_global_model.tflite")

    return global_accuracies, teacher_acc


if __name__ == "__main__":
    start_time = time.time()
    print("🚀 Starting Lightweight Federated Meta-Learning Training (128->64 Architecture)...\n")

    # 运行联邦学习 + 元学习训练 (IID模式)
    print("\n=== Running IID Mode ===")
    iid_accuracies, teacher_acc = federated_meta_training(
        X_train=X_train,
        y_train=y_train,
        num_clients=10,
        num_iterations=25,
        use_noniid=False
    )

    # 运行联邦学习 + 元学习训练 (Non-IID模式)
    print("\n=== Running Non-IID Mode ===")
    non_iid_accuracies, _ = federated_meta_training(
        X_train=X_train,
        y_train=y_train,
        num_clients=10,
        num_iterations=25,
        use_noniid=True
    )

    # 绘制准确率变化曲线
    plt.figure(figsize=(12, 6))
    plt.plot(iid_accuracies, label="IID", linestyle='-', marker='o', color='blue')
    plt.plot(non_iid_accuracies, label="Non-IID", linestyle='-', marker='s', color='red')
    plt.axhline(y=teacher_acc, color='green', linestyle='--', label='Teacher Model')
    plt.xlabel("Iteration")
    plt.ylabel("Global Model Accuracy")
    plt.title("Comparison of Accuracy in IID vs Non-IID (128->64 Lightweight Model)")
    plt.legend()
    plt.grid(True)
    plt.show()

    end_time = time.time()
    print(f"\n✅ Finished. Total time: {end_time - start_time:.2f} seconds.")