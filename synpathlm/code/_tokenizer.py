import os
import re

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


# with open(os.path.join(THIS_DIR, "spacegroups.txt"), "rt") as f:
#     SPACE_GROUPS = [sg.strip() for sg in f.readlines()]

ATOMS = ["Si", "C", "Pb", "I", "Br", "Cl", "Eu", "O", "Fe", "Sb", "In", "S", "N", "U", "Mn", "Lu", "Se", "Tl", "Hf",
         "Ir", "Ca", "Ta", "Cr", "K", "Pm", "Mg", "Zn", "Cu", "Sn", "Ti", "B", "W", "P", "H", "Pd", "As", "Co", "Np",
         "Tc", "Hg", "Pu", "Al", "Tm", "Tb", "Ho", "Nb", "Ge", "Zr", "Cd", "V", "Sr", "Ni", "Rh", "Th", "Na", "Ru",
         "La", "Re", "Y", "Er", "Ce", "Pt", "Ga", "Li", "Cs", "F", "Ba", "Te", "Mo", "Gd", "Pr", "Bi", "Sc", "Ag", "Rb",
         "Dy", "Yb", "Nd", "Au", "Os", "Pa", "Sm", "Be", "Ac", "Xe", "Kr", "He", "Ne", "Ar",
         "Po", "At", "Rn", "Fr", "Ra", 
         "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"]  

DIGITS = [str(d) for d in list(range(10))]


# 添加操作类型
KEYWORDS = [
    "<target>", "<precursors>", "<type>", "<operations>", "<end>",
    "dry", "calcin", "null" ,"solution", 'solid-state','sol-gel','sinter','anneal'
]

SYMBOLS = [
    "x", "y", "z", ".", "(", ")", "'", ",", " ", "\n",
    "|", ":", "<", ">"  # 新增符号
]

UNK_TOKEN = "<unk>"


class JSONTokenizer:
    def __init__(self):
        self._tokens = list(self.atoms())
        self._tokens.extend(self.digits())
        self._tokens.extend(self.keywords())
        self._tokens.extend(self.symbols())

        # # 处理空间组（如果存在）
        # space_groups_sg = []
        # if SPACE_GROUPS:
        #     space_groups_sg = [sg + "_sg" for sg in SPACE_GROUPS]
        #     self._tokens.extend(space_groups_sg)

        # 排序和转义
        self._escaped_tokens = [re.escape(token) for token in self._tokens]
        self._escaped_tokens.sort(key=len, reverse=True)

        self._tokens_with_unk = list(self._tokens)
        self._tokens_with_unk.append(UNK_TOKEN)

        # 创建映射
        self._token_to_id = {ch: i for i, ch in enumerate(self._tokens_with_unk)}
        self._id_to_token = {i: ch for i, ch in enumerate(self._tokens_with_unk)}
        
        # # 处理空间组映射
        # for sg in space_groups_sg:
        #     self._id_to_token[self.token_to_id[sg]] = sg.replace("_sg", "")

    @staticmethod
    def atoms():
        return ATOMS

    @staticmethod
    def digits():
        return DIGITS
    
    @staticmethod
    def symbols():
        return SYMBOLS  # 使用新的符号列表

    @staticmethod
    def keywords():
        kws = list(KEYWORDS)
        # kws.extend(EXTENDED_KEYWORDS)
        return kws


    # @staticmethod
    # def space_groups():
    #     return SPACE_GROUPS

    @property
    def token_to_id(self):
        return dict(self._token_to_id)

    @property
    def id_to_token(self):
        return dict(self._id_to_token)

    def encode(self, tokens):
        # encoder: take a list of tokens, output a list of integers
        return [self._token_to_id[t] for t in tokens]

    def decode(self, ids):
        # decoder: take a list of integers (i.e. encoded tokens), output a string
        return ''.join([self._id_to_token[i] for i in ids])


    def tokenize_text(self, text_string):
        """专门处理材料文本的分词方法"""
        # 创建匹配模式
        token_pattern = '|'.join(self._escaped_tokens)
        full_pattern = f'({token_pattern}|\\w+)'
        
        # 分词
        tokens = re.findall(full_pattern, text_string)
        return [token if token in self._tokens else UNK_TOKEN for token in tokens]
