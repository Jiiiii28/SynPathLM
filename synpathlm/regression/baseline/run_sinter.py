import json
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings('ignore')

# 原子列表（用于特征化）
ATOMS = ["Si", "C", "Pb", "I", "Br", "Cl", "Eu", "O", "Fe", "Sb", "In", "S", "N", "U", "Mn", "Lu", "Se", "Tl", "Hf",
         "Ir", "Ca", "Ta", "Cr", "K", "Pm", "Mg", "Zn", "Cu", "Sn", "Ti", "B", "W", "P", "H", "Pd", "As", "Co", "Np",
         "Tc", "Hg", "Pu", "Al", "Tm", "Tb", "Ho", "Nb", "Ge", "Zr", "Cd", "V", "Sr", "Ni", "Rh", "Th", "Na", "Ru",
         "La", "Re", "Y", "Er", "Ce", "Pt", "Ga", "Li", "Cs", "F", "Ba", "Te", "Mo", "Gd", "Pr", "Bi", "Sc", "Ag", "Rb",
         "Dy", "Yb", "Nd", "Au", "Os", "Pa", "Sm", "Be", "Ac", "Xe", "Kr", "He", "Ne", "Ar",
         "Po", "At", "Rn", "Fr", "Ra", 
         "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"]

# 定义神经网络回归模型
class NeuralNetworkRegressor(nn.Module):
    def __init__(self, input_size, hidden_sizes, dropout_rate=0.2):
        super(NeuralNetworkRegressor, self).__init__()
        self.layers = nn.ModuleList()
        
        # 输入层到第一个隐藏层
        self.layers.append(nn.Linear(input_size, hidden_sizes[0]))
        self.layers.append(nn.ReLU())
        self.layers.append(nn.Dropout(dropout_rate))
        
        # 添加更多隐藏层
        for i in range(1, len(hidden_sizes)):
            self.layers.append(nn.Linear(hidden_sizes[i-1], hidden_sizes[i]))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout_rate))
        
        # 输出层 - 回归任务只需要一个输出节点
        self.layers.append(nn.Linear(hidden_sizes[-1], 1))
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class InorganicReactionRegressor:
    def __init__(self):
        self.models = {
            'rf': RandomForestRegressor(random_state=42),
            'xgb': XGBRegressor(random_state=42),
            'lr': Ridge(random_state=42),  # 使用Ridge回归代替普通线性回归，避免过拟合
            'nn': None  # 神经网络模型将在训练时创建
        }
        
        # 定义超参数网格
        self.param_grids = {
            'rf': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'xgb': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            },
            'lr': {
                'alpha': [0.1, 1.0, 10.0]  # Ridge回归的正则化参数
            },
            'nn': {
                'hidden_sizes': [[64], [128], [64, 32], [128, 64]],
                'learning_rate': [0.001, 0.01, 0.1],
                'batch_size': [16, 32, 64],
                'epochs': [50, 100, 150],
                'dropout_rate': [0.1, 0.2, 0.3]
            }
        }
        
        self.scaler = StandardScaler()
        self.feature_mode = None
        self.best_params = {}
        
    def load_data(self, train_path, val_path, test_path):
        """加载数据"""
        with open(train_path, 'r') as f:
            self.train_data = json.load(f)
        with open(val_path, 'r') as f:
            self.val_data = json.load(f)
        with open(test_path, 'r') as f:
            self.test_data = json.load(f)
            
    def validate_formula(self, formula):
        """验证化学式是否有效"""
        # 检查是否为字符串
        if not isinstance(formula, str):
            return False
            
        # 检查是否为空或只包含空白字符
        if not formula.strip():
            return False
            
        # 检查是否包含明显的非化学式字符（如逗号、分号等）
        if re.search(r'[,\\\/;]', formula):
            return False
            
        # 检查是否包含至少一个字母
        if not re.search(r'[a-zA-Z]', formula):
            return False
            
        return True
    
    def extract_chemical_formula(self, formula_str):
        """从可能包含额外字符的字符串中提取化学式"""
        # 如果已经是有效的化学式，直接返回
        if self.validate_formula(formula_str):
            return formula_str
            
        # 尝试从字符串中提取化学式部分
        # 化学式通常以字母开头，可能包含数字和括号
        match = re.search(r'([A-Z][a-z]?\d*([A-Z][a-z]?\d*)*|\([^)]+\)\d+)', formula_str)
        if match:
            return match.group(1)
            
        # 如果无法提取，返回None
        return None
    
    def featurize_target(self, target_formula):
        """将目标化合物转换为元素分数特征"""
        try:
            # 验证并提取化学式
            clean_formula = self.extract_chemical_formula(target_formula)
            if clean_formula is None:
                print(f"无法提取有效的化学式: {target_formula}")
                return np.zeros(len(ATOMS))
                
            comp = Composition(clean_formula)
            element_dict = comp.get_el_amt_dict()
            total = sum(element_dict.values())
            
            # 创建元素分数向量
            features = np.zeros(len(ATOMS))
            for element, amount in element_dict.items():
                if element in ATOMS:
                    idx = ATOMS.index(element)
                    features[idx] = amount / total
                    
            return features
        except Exception as e:
            print(f"处理目标化学式 {target_formula} 时出错: {e}")
            # 返回全零向量作为占位符
            return np.zeros(len(ATOMS))
    
    def featurize_precursors(self, precursors):
        """将前驱体列表转换为特征"""
        # 前驱体元素分数特征（平均值）
        element_features = np.zeros(len(ATOMS))
        valid_precursor_count = 0
        
        for precursor in precursors:
            try:
                # 验证并提取化学式
                clean_precursor = self.extract_chemical_formula(precursor)
                if clean_precursor is None:
                    print(f"无法提取有效的化学式: {precursor}")
                    continue
                    
                comp = Composition(clean_precursor)
                element_dict = comp.get_el_amt_dict()
                total = sum(element_dict.values())
                
                for element, amount in element_dict.items():
                    if element in ATOMS:
                        idx = ATOMS.index(element)
                        element_features[idx] += amount / total
                
                valid_precursor_count += 1
            except Exception as e:
                print(f"处理前驱体 {precursor} 时出错: {e}")
                continue
                
        if valid_precursor_count > 0:
            element_features /= valid_precursor_count
            
        return element_features
    
    def prepare_features(self, data, mode='both'):
        """准备特征矩阵和标签"""
        X = []
        y = []
        skipped_count = 0
        
        for item in data:
            try:
                target_feats = self.featurize_target(item['target'])
                precursor_feats = self.featurize_precursors(item['precursors'])
                
                if mode == 'target_only':
                    features = target_feats
                elif mode == 'precursor_only':
                    features = precursor_feats
                else:  # both
                    features = np.concatenate([target_feats, precursor_feats])
                    
                X.append(features)
                y.append(item['temp'])
            except Exception as e:
                print(f"跳过条目 {item.get('id', 'unknown')} 由于错误: {e}")
                skipped_count += 1
                continue
                
        X = np.array(X)
        y = np.array(y)
        
        if skipped_count > 0:
            print(f"跳过了 {skipped_count} 个条目由于错误")
            
        return X, y
    
    def train_neural_network(self, X_train, y_train, X_val, y_val, params):
        """训练神经网络模型"""
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).view(-1, 1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).view(-1, 1)
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True)
        
        # 确定输入大小
        input_size = X_train.shape[1]
        
        # 创建模型
        model = NeuralNetworkRegressor(input_size, params['hidden_sizes'], params['dropout_rate'])
        criterion = nn.MSELoss()  # 回归任务使用MSE损失
        optimizer = optim.Adam(model.parameters(), lr=params['learning_rate'])
        
        # 训练模型
        best_val_rmse = float('inf')
        best_model = None
        
        for epoch in range(params['epochs']):
            # 训练阶段
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
            
            # 验证阶段
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                val_rmse = np.sqrt(mean_squared_error(y_val, val_outputs.numpy()))
                
                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_model = model.state_dict().copy()
        
        # 加载最佳模型
        model.load_state_dict(best_model)
        return model, best_val_rmse
    
    def evaluate_neural_network(self, model, X_test, y_test):
        """评估神经网络模型"""
        X_test_tensor = torch.FloatTensor(X_test)
        
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            test_preds = test_outputs.numpy().flatten()
            
        mae = mean_absolute_error(y_test, test_preds)
        r2 = r2_score(y_test, test_preds)
        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        
        return mae, r2, rmse, test_preds
    
    def hyperparameter_tuning(self, X_train, y_train, X_val, y_val, model_name):
        """使用网格搜索进行超参数优化"""
        if model_name == 'nn':
            # 神经网络超参数优化
            best_rmse = float('inf')
            best_params = None
            best_model = None
            
            # 生成所有参数组合
            from itertools import product
            param_combinations = list(product(
                self.param_grids['nn']['hidden_sizes'],
                self.param_grids['nn']['learning_rate'],
                self.param_grids['nn']['batch_size'],
                self.param_grids['nn']['epochs'],
                self.param_grids['nn']['dropout_rate']
            ))
            
            # 随机选择部分组合进行尝试（避免计算量过大）
            np.random.shuffle(param_combinations)
            n_trials = min(10, len(param_combinations))  # 最多尝试10种组合
            
            for i in range(n_trials):
                hidden_sizes, lr, batch_size, epochs, dropout_rate = param_combinations[i]
                params = {
                    'hidden_sizes': hidden_sizes,
                    'learning_rate': lr,
                    'batch_size': batch_size,
                    'epochs': epochs,
                    'dropout_rate': dropout_rate
                }
                
                try:
                    model, rmse = self.train_neural_network(X_train, y_train, X_val, y_val, params)
                    print(f"尝试参数 {params}: 验证RMSE = {rmse:.4f}")
                    
                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_params = params
                        best_model = model
                except Exception as e:
                    print(f"参数 {params} 训练失败: {e}")
                    continue
            
            print(f"{model_name} 最佳参数: {best_params}")
            print(f"{model_name} 最佳验证RMSE: {best_rmse:.4f}")
            
            return best_model, best_params
        else:
            # 传统机器学习模型的超参数优化
            # 合并训练和验证集用于网格搜索
            X_combined = np.vstack([X_train, X_val])
            y_combined = np.concatenate([y_train, y_val])
            
            # 创建预定义分割（训练集为0，验证集为-1）
            split_index = [-1] * len(X_train) + [0] * len(X_val)
            ps = PredefinedSplit(test_fold=split_index)
            
            # 执行网格搜索
            grid_search = GridSearchCV(
                estimator=self.models[model_name],
                param_grid=self.param_grids[model_name],
                cv=ps,
                scoring='neg_root_mean_squared_error',  # 使用负RMSE作为评分
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_combined, y_combined)
            
            print(f"{model_name} 最佳参数: {grid_search.best_params_}")
            print(f"{model_name} 最佳交叉验证分数 (负RMSE): {grid_search.best_score_:.4f}")
            
            return grid_search.best_estimator_, grid_search.best_params_
    
    def train_and_evaluate(self, mode='both'):
        """训练和评估模型"""
        self.feature_mode = mode
        
        # 准备特征
        X_train, y_train = self.prepare_features(self.train_data, mode)
        X_val, y_val = self.prepare_features(self.val_data, mode)
        X_test, y_test = self.prepare_features(self.test_data, mode)
        
        # 检查是否有足够的数据
        if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
            print(f"警告: 使用 {mode} 特征时没有足够的数据")
            return {}
        
        # 标准化特征
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        
        results = {}
        
        for model_name in self.models.keys():
            print(f"\n正在为 {model_name} 进行超参数调优...")
            
            try:
                # 超参数调优
                best_model, best_params = self.hyperparameter_tuning(X_train, y_train, X_val, y_val, model_name)
                self.best_params[model_name] = best_params
                
                if model_name == 'nn':
                    # 使用最佳参数在整个训练+验证集上训练最终模型
                    X_train_val = np.vstack([X_train, X_val])
                    y_train_val = np.concatenate([y_train, y_val])
                    
                    # 重新训练最终模型
                    final_model, _ = self.train_neural_network(
                        X_train_val, y_train_val, X_val, y_val, best_params
                    )
                    
                    # 在测试集上评估
                    mae, r2, rmse, y_pred = self.evaluate_neural_network(final_model, X_test, y_test)
                else:
                    # 使用最佳参数在整个训练+验证集上训练最终模型
                    X_train_val = np.vstack([X_train, X_val])
                    y_train_val = np.concatenate([y_train, y_val])
                    
                    final_model = best_model
                    final_model.fit(X_train_val, y_train_val)
                    
                    # 在测试集上预测
                    y_pred = final_model.predict(X_test)
                    
                    # 计算指标
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                
                results[model_name] = {
                    'mae': mae,
                    'r2': r2,
                    'rmse': rmse,
                    'model': final_model,
                    'predictions': y_pred,
                    'true_values': y_test
                }
                
                print(f"{model_name} ({mode}) - MAE: {mae:.4f}, R2: {r2:.4f}, RMSE: {rmse:.4f}")
            except Exception as e:
                print(f"训练 {model_name} 模型时出错: {e}")
                continue
            
        return results
    
    def run_all_modes(self):
        """运行所有特征模式"""
        all_results = {}
        
        for mode in ['target_only', 'precursor_only', 'both']:
            print(f"\n=== 使用 {mode} 特征 ===")
            results = self.train_and_evaluate(mode)
            all_results[mode] = results
            
        return all_results
    
    def plot_results(self, results):
        """绘制结果图表"""
        models = ['rf', 'xgb', 'lr', 'nn']
        modes = ['target_only', 'precursor_only', 'both']
        metrics = ['mae', 'r2', 'rmse']
        
        # 创建结果DataFrame以便可视化
        data = []
        for mode in modes:
            for model in models:
                if model in results[mode]:  # 确保模型有结果
                    for metric in metrics:
                        data.append({
                            'model': model,
                            'mode': mode,
                            'metric': metric,
                            'value': results[mode][model][metric]
                        })
                    
        if not data:
            print("没有可用的结果数据")
            return pd.DataFrame()
            
        df = pd.DataFrame(data)
        
        # 绘制结果
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, metric in enumerate(metrics):
            metric_df = df[df['metric'] == metric]
            if not metric_df.empty:
                pivot_df = metric_df.pivot(index='model', columns='mode', values='value')
                
                # 对于R2指标，我们希望值越高越好，所以使用条形图
                if metric == 'r2':
                    pivot_df.plot(kind='bar', ax=axes[i], title=f'{metric.upper()} (越高越好)')
                else:  # 对于MAE和RMSE，我们希望值越低越好
                    pivot_df.plot(kind='bar', ax=axes[i], title=f'{metric.upper()} (越低越好)')
                
                axes[i].set_ylabel(metric.upper())
                axes[i].tick_params(axis='x', rotation=45)
            else:
                axes[i].set_title(f"No data for {metric}")
                
        plt.tight_layout()
        plt.savefig('regression_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return df

# 使用示例
if __name__ == "__main__":
    # 初始化回归器
    regressor = InorganicReactionRegressor()
    
    # 加载数据 - 请替换为您的实际文件路径
    train_path = '/lab/Jky/code/SynPathLM/synpathlm/regression/baseline/sinter/train.json'
    val_path = '/lab/Jky/code/SynPathLM/synpathlm/regression/baseline/sinter/val.json'
    test_path = '/lab/Jky/code/SynPathLM/synpathlm/regression/baseline/sinter/test.json'
    
    regressor.load_data(train_path, val_path, test_path)
    
    # 运行所有特征模式
    results = regressor.run_all_modes()
    
    # 可视化结果
    df_results = regressor.plot_results(results)
    
    # 打印最佳参数
    print("\n=== 最佳超参数 ===")
    for model_name, params in regressor.best_params.items():
        print(f"{model_name}: {params}")
    
    # 保存结果到CSV文件
    if not df_results.empty:
        df_results.to_csv('/lab/Jky/code/SynPathLM/synpathlm/regression/baseline/sinter/sinter_regression_results.csv', index=False)
        print("\n结果已保存到 sinter_regression_results.csv")
        
        # 创建详细结果表
        detailed_results = []
        for mode in ['target_only', 'precursor_only', 'both']:
            for model in ['rf', 'xgb', 'lr', 'nn']:
                if model in results[mode]:
                    detailed_results.append({
                        'model': model,
                        'mode': mode,
                        'mae': results[mode][model]['mae'],
                        'r2': results[mode][model]['r2'],
                        'rmse': results[mode][model]['rmse']
                    })
        
        df_detailed = pd.DataFrame(detailed_results)
        df_detailed.to_csv('/lab/Jky/code/SynPathLM/synpathlm/regression/baseline/sinter/sinter_detailed_regression_results.csv', index=False)
        print("详细结果已保存到 sinter_detailed_regression_results.csv")
    else:
        print("\n没有结果可保存")