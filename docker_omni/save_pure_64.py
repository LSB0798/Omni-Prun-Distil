import soundfile as sf
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
import torch
import os
import json
from collections import OrderedDict
"""
该蒸馏问题在于专家裁剪之后，没有进行0-23重排序
同时没有重新初始化路由器
"""

all_layers_expert_usage = {
    'layer_0': [0, 2, 3, 4, 12, 13, 18, 21, 22, 24, 26, 27, 28, 29, 30, 31, 32, 33, 38, 41, 46, 47, 49, 50, 51, 53, 60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 72, 75, 80, 83, 84, 86, 87, 89, 91, 93, 95, 99, 101, 103, 104, 105, 106, 107, 109, 111, 115, 118, 120, 121, 122, 124, 126, 127], 
    'layer_1': [2, 3, 6, 7, 8, 9, 10, 11, 16, 19, 20, 21, 23, 26, 28, 29, 34, 39, 45, 46, 47, 48, 49, 50, 53, 58, 60, 61, 62, 63, 66, 67, 69, 70, 74, 75, 76, 78, 83, 84, 85, 86, 87, 89, 90, 91, 92, 96, 98, 99, 100, 105, 107, 110, 113, 114, 115, 116, 117, 119, 122, 123, 125, 127], 
    'layer_2': [2, 4, 7, 8, 9, 10, 13, 14, 15, 16, 22, 24, 25, 31, 35, 37, 38, 40, 41, 45, 46, 47, 49, 51, 52, 53, 54, 55, 56, 58, 62, 64, 67, 68, 69, 70, 71, 72, 73, 74, 76, 77, 84, 85, 87, 88, 90, 93, 94, 95, 97, 100, 104, 107, 115, 116, 117, 119, 120, 121, 122, 123, 125, 127], 
    'layer_3': [0, 1, 2, 3, 4, 6, 7, 10, 11, 12, 13, 16, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 36, 37, 39, 40, 41, 47, 50, 51, 54, 56, 59, 61, 62, 64, 70, 73, 75, 76, 77, 79, 82, 84, 87, 89, 92, 94, 99, 100, 105, 106, 107, 111, 112, 113, 115, 117, 120, 121, 122, 123, 124, 127], 
    'layer_4': [0, 2, 5, 10, 13, 14, 22, 23, 25, 26, 27, 29, 32, 39, 40, 46, 47, 50, 52, 53, 56, 57, 58, 60, 63, 64, 65, 67, 70, 72, 74, 76, 77, 79, 81, 82, 83, 85, 87, 88, 89, 90, 91, 92, 93, 95, 98, 99, 100, 101, 102, 104, 105, 106, 107, 111, 113, 114, 115, 116, 118, 120, 122, 126], 
    'layer_5': [1, 5, 6, 8, 9, 13, 16, 17, 18, 21, 22, 24, 25, 30, 32, 33, 34, 37, 38, 40, 42, 44, 47, 48, 49, 51, 54, 56, 58, 59, 61, 64, 66, 67, 68, 73, 75, 76, 78, 80, 81, 82, 83, 84, 87, 90, 96, 97, 98, 99, 101, 103, 105, 106, 107, 108, 110, 111, 114, 115, 116, 123, 125, 126], 
    'layer_6': [3, 4, 6, 7, 8, 10, 12, 13, 14, 16, 18, 20, 23, 24, 26, 27, 29, 30, 32, 34, 35, 38, 42, 44, 49, 52, 53, 54, 55, 56, 58, 61, 63, 65, 71, 73, 75, 78, 79, 83, 84, 85, 86, 87, 89, 91, 93, 94, 96, 99, 100, 104, 105, 108, 109, 110, 112, 118, 120, 121, 123, 125, 126, 127], 
    'layer_7': [1, 2, 5, 7, 8, 9, 10, 15, 18, 19, 20, 22, 24, 26, 30, 32, 34, 37, 38, 39, 43, 45, 46, 47, 48, 49, 50, 51, 53, 56, 59, 60, 62, 66, 67, 68, 69, 70, 72, 73, 74, 75, 77, 78, 81, 87, 91, 92, 93, 95, 99, 100, 101, 104, 108, 109, 110, 111, 112, 115, 123, 124, 126, 127], 
    'layer_8': [2, 4, 8, 9, 11, 14, 15, 16, 17, 20, 24, 26, 27, 28, 33, 36, 38, 39, 40, 41, 44, 45, 46, 47, 48, 51, 52, 57, 61, 64, 65, 67, 76, 77, 78, 80, 81, 83, 84, 85, 88, 89, 90, 95, 98, 99, 101, 103, 105, 106, 107, 109, 111, 113, 114, 116, 117, 121, 122, 123, 124, 125, 126, 127], 
    'layer_9': [0, 1, 2, 7, 9, 10, 12, 16, 18, 22, 27, 28, 32, 33, 34, 35, 36, 37, 38, 39, 41, 43, 45, 46, 48, 49, 50, 52, 53, 55, 56, 61, 62, 64, 65, 69, 71, 73, 79, 81, 82, 84, 92, 94, 96, 97, 99, 101, 103, 104, 105, 106, 107, 108, 110, 111, 113, 114, 116, 117, 122, 124, 125, 127], 
    'layer_10': [2, 3, 6, 9, 13, 14, 16, 18, 19, 20, 24, 25, 26, 31, 33, 35, 39, 40, 43, 47, 52, 53, 56, 57, 61, 63, 64, 66, 68, 69, 70, 73, 74, 75, 76, 78, 82, 83, 84, 85, 87, 88, 92, 94, 95, 96, 97, 98, 99, 103, 105, 106, 107, 108, 109, 110, 112, 113, 114, 119, 120, 121, 123, 126], 
    'layer_11': [3, 7, 8, 11, 13, 16, 18, 19, 21, 23, 24, 25, 26, 28, 29, 30, 33, 36, 37, 40, 43, 44, 46, 47, 49, 50, 51, 52, 54, 55, 58, 60, 61, 63, 67, 68, 69, 71, 75, 76, 78, 79, 86, 87, 89, 90, 94, 98, 99, 101, 104, 105, 106, 107, 108, 109, 111, 115, 116, 118, 119, 121, 122, 125], 
    'layer_12': [2, 8, 9, 11, 12, 13, 15, 20, 21, 23, 24, 25, 26, 28, 30, 32, 34, 36, 37, 38, 39, 40, 41, 42, 43, 46, 47, 52, 53, 54, 55, 56, 60, 63, 65, 68, 69, 73, 74, 75, 76, 78, 80, 85, 86, 87, 92, 96, 97, 99, 100, 103, 106, 107, 108, 109, 110, 112, 113, 114, 115, 118, 123, 127], 
    'layer_13': [0, 2, 4, 6, 10, 12, 13, 15, 16, 18, 19, 24, 26, 27, 28, 38, 41, 42, 44, 47, 48, 55, 57, 58, 60, 65, 66, 69, 71, 73, 74, 75, 76, 77, 78, 79, 81, 82, 84, 88, 89, 91, 92, 93, 95, 98, 101, 102, 103, 104, 105, 107, 109, 111, 113, 115, 117, 118, 119, 121, 123, 124, 125, 127], 
    'layer_14': [0, 1, 4, 7, 8, 10, 11, 12, 14, 15, 16, 17, 18, 20, 23, 28, 30, 32, 34, 39, 40, 44, 46, 47, 48, 51, 52, 59, 60, 61, 62, 63, 66, 67, 71, 73, 76, 79, 80, 81, 82, 84, 85, 86, 89, 90, 91, 93, 99, 100, 101, 105, 107, 109, 110, 111, 114, 115, 116, 121, 123, 125, 126, 127], 
    'layer_15': [1, 2, 4, 7, 8, 9, 10, 13, 14, 16, 17, 18, 24, 29, 30, 32, 34, 37, 38, 49, 52, 55, 57, 58, 59, 60, 61, 64, 67, 69, 70, 71, 72, 76, 77, 79, 81, 83, 85, 87, 88, 89, 90, 91, 93, 94, 95, 96, 98, 100, 101, 102, 103, 104, 106, 107, 108, 109, 112, 121, 122, 123, 124, 127], 
    'layer_16': [2, 3, 4, 7, 8, 11, 12, 13, 15, 17, 20, 22, 26, 28, 29, 33, 34, 38, 39, 40, 41, 42, 43, 45, 48, 50, 51, 52, 53, 54, 55, 60, 63, 65, 70, 71, 73, 74, 75, 77, 78, 79, 81, 82, 83, 87, 89, 91, 92, 97, 99, 102, 103, 105, 108, 110, 111, 114, 115, 118, 119, 121, 123, 124], 
    'layer_17': [1, 2, 6, 9, 10, 14, 15, 17, 18, 19, 21, 28, 30, 35, 38, 39, 40, 41, 42, 45, 46, 48, 49, 52, 53, 55, 56, 59, 63, 64, 65, 66, 68, 69, 72, 73, 74, 75, 78, 79, 80, 84, 85, 87, 90, 91, 92, 94, 99, 100, 106, 109, 110, 112, 115, 117, 119, 120, 121, 122, 123, 124, 126, 127], 
    'layer_18': [1, 2, 3, 6, 8, 10, 11, 13, 14, 15, 16, 18, 23, 24, 27, 29, 34, 38, 40, 42, 44, 49, 52, 53, 54, 55, 56, 58, 61, 63, 65, 70, 71, 73, 75, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 99, 100, 105, 106, 109, 110, 112, 118, 121, 123, 125, 127], 
    'layer_19': [1, 2, 5, 8, 9, 16, 18, 19, 20, 21, 22, 23, 24, 26, 27, 30, 32, 34, 38, 39, 42, 43, 45, 46, 48, 49, 50, 51, 53, 54, 59, 60, 62, 65, 66, 68, 70, 72, 73, 74, 75, 80, 81, 86, 87, 91, 93, 95, 96, 97, 99, 101, 103, 106, 108, 109, 110, 111, 112, 114, 115, 124, 126, 127], 
    'layer_20': [2, 4, 5, 6, 8, 9, 11, 12, 14, 15, 16, 17, 19, 24, 26, 27, 28, 29, 33, 36, 38, 39, 40, 41, 44, 46, 47, 48, 51, 54, 56, 57, 59, 61, 64, 65, 66, 68, 76, 78, 79, 80, 83, 84, 85, 95, 99, 101, 103, 105, 106, 107, 109, 110, 113, 116, 118, 121, 122, 123, 124, 125, 126, 127], 
    'layer_21': [0, 1, 2, 7, 9, 10, 12, 15, 18, 19, 22, 25, 28, 32, 33, 34, 35, 37, 38, 41, 43, 45, 46, 47, 48, 49, 52, 55, 56, 61, 62, 63, 64, 65, 69, 71, 81, 83, 84, 88, 92, 94, 96, 97, 98, 99, 103, 104, 105, 107, 108, 110, 111, 113, 114, 115, 116, 117, 119, 120, 122, 124, 125, 127], 
    'layer_22': [2, 3, 9, 11, 13, 14, 16, 18, 19, 22, 23, 24, 25, 26, 33, 34, 35, 39, 40, 42, 47, 52, 53, 56, 57, 61, 64, 66, 68, 69, 73, 75, 76, 78, 82, 83, 84, 85, 86, 87, 88, 90, 92, 93, 94, 95, 96, 97, 98, 103, 105, 107, 108, 110, 112, 114, 115, 116, 119, 120, 121, 122, 123, 126], 
    'layer_23': [3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 21, 22, 23, 24, 25, 26, 28, 29, 30, 33, 37, 40, 42, 43, 46, 49, 50, 52, 58, 61, 63, 65, 66, 67, 71, 76, 79, 86, 87, 92, 94, 96, 97, 98, 99, 100, 101, 104, 105, 107, 108, 109, 111, 114, 115, 116, 117, 118, 119, 120, 122, 125], 
    'layer_24': [0, 2, 8, 9, 11, 12, 15, 19, 20, 21, 24, 25, 26, 28, 30, 32, 33, 34, 36, 37, 38, 39, 40, 42, 43, 46, 47, 48, 52, 53, 54, 56, 58, 63, 65, 67, 69, 74, 75, 76, 78, 83, 85, 87, 92, 96, 97, 99, 100, 101, 103, 106, 108, 109, 110, 111, 113, 114, 118, 120, 122, 123, 124, 127], 
    'layer_25': [0, 2, 4, 6, 10, 12, 13, 15, 16, 18, 19, 20, 23, 24, 25, 26, 28, 31, 32, 35, 41, 43, 53, 55, 57, 58, 59, 60, 63, 66, 71, 72, 73, 74, 75, 76, 77, 78, 79, 81, 82, 84, 86, 89, 91, 93, 95, 99, 101, 102, 103, 104, 107, 109, 111, 112, 113, 115, 118, 119, 121, 123, 124, 127], 
    'layer_26': [0, 2, 4, 7, 8, 11, 12, 15, 16, 17, 18, 20, 21, 22, 23, 28, 32, 34, 39, 40, 43, 44, 46, 47, 48, 49, 51, 52, 59, 60, 61, 62, 63, 64, 70, 71, 73, 76, 79, 80, 81, 82, 84, 87, 89, 90, 91, 92, 93, 99, 100, 101, 103, 105, 106, 107, 109, 110, 111, 114, 115, 116, 118, 126], 
    'layer_27': [0, 1, 2, 8, 9, 10, 14, 16, 17, 18, 20, 21, 24, 27, 30, 32, 34, 44, 45, 49, 50, 54, 55, 58, 59, 60, 61, 63, 67, 69, 70, 71, 72, 77, 83, 85, 87, 89, 90, 91, 94, 95, 96, 98, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 115, 118, 120, 121, 122, 124, 126, 127], 
    'layer_28': [2, 6, 7, 11, 12, 13, 15, 20, 22, 26, 28, 29, 33, 34, 39, 40, 41, 44, 45, 46, 50, 51, 52, 53, 54, 55, 58, 60, 63, 65, 66, 70, 71, 72, 73, 74, 75, 77, 78, 79, 81, 82, 83, 87, 89, 91, 92, 95, 99, 100, 102, 103, 105, 108, 109, 110, 111, 114, 115, 118, 119, 121, 123, 124], 
    'layer_29': [0, 1, 2, 6, 14, 15, 17, 18, 21, 28, 30, 32, 35, 36, 38, 39, 40, 42, 45, 46, 48, 49, 52, 53, 54, 55, 56, 59, 60, 61, 63, 64, 65, 66, 68, 69, 72, 73, 74, 76, 79, 84, 85, 87, 88, 92, 96, 99, 100, 106, 109, 110, 112, 115, 117, 118, 119, 120, 121, 122, 123, 124, 126, 127], 
    'layer_30': [3, 6, 8, 10, 11, 14, 15, 16, 18, 23, 24, 27, 29, 30, 33, 34, 38, 42, 43, 49, 50, 52, 53, 54, 55, 56, 58, 61, 62, 63, 65, 70, 71, 72, 73, 75, 78, 79, 82, 83, 84, 86, 87, 88, 89, 90, 91, 92, 94, 95, 96, 99, 100, 105, 109, 112, 115, 118, 119, 120, 123, 125, 126, 127], 
    'layer_31': [1, 2, 8, 11, 15, 18, 19, 20, 22, 26, 30, 32, 34, 35, 38, 39, 43, 45, 46, 48, 49, 50, 51, 53, 54, 59, 60, 62, 65, 66, 67, 70, 72, 74, 75, 80, 81, 87, 88, 91, 92, 93, 95, 96, 99, 100, 101, 103, 104, 106, 107, 108, 109, 110, 111, 112, 114, 115, 118, 120, 122, 124, 126, 127], 
    'layer_32': [2, 4, 5, 6, 8, 9, 11, 12, 15, 16, 17, 19, 20, 24, 26, 27, 28, 36, 37, 38, 39, 40, 41, 44, 46, 47, 48, 50, 52, 54, 57, 61, 64, 65, 66, 68, 74, 76, 78, 79, 80, 81, 83, 84, 95, 98, 101, 102, 103, 105, 106, 107, 109, 112, 113, 116, 117, 118, 121, 122, 123, 124, 125, 127], 
    'layer_33': [0, 1, 2, 7, 9, 10, 15, 18, 22, 25, 27, 28, 32, 33, 34, 35, 38, 39, 40, 41, 43, 45, 46, 47, 48, 49, 52, 56, 61, 62, 64, 65, 71, 73, 75, 77, 79, 81, 83, 84, 85, 90, 92, 94, 96, 97, 98, 99, 103, 104, 105, 108, 110, 111, 113, 114, 115, 116, 117, 120, 122, 124, 125, 127], 
    'layer_34': [2, 3, 6, 9, 11, 13, 14, 15, 16, 22, 23, 24, 25, 26, 28, 29, 33, 34, 35, 37, 39, 40, 46, 51, 52, 54, 55, 56, 57, 61, 66, 67, 69, 71, 73, 75, 78, 84, 85, 87, 88, 90, 92, 93, 94, 95, 96, 97, 98, 103, 105, 107, 108, 109, 110, 113, 119, 120, 121, 122, 123, 124, 126, 127], 
    'layer_35': [1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19, 21, 22, 23, 24, 25, 27, 28, 29, 30, 33, 35, 40, 41, 42, 43, 46, 49, 55, 58, 61, 63, 65, 66, 68, 70, 71, 73, 76, 79, 86, 87, 89, 92, 94, 97, 99, 100, 101, 103, 104, 107, 109, 110, 111, 114, 117, 118, 120, 123, 125], 
    'layer_36': [0, 3, 8, 9, 11, 12, 13, 15, 19, 20, 23, 24, 25, 26, 33, 34, 35, 36, 37, 38, 39, 40, 41, 43, 47, 48, 49, 52, 53, 54, 55, 56, 59, 60, 62, 65, 66, 69, 74, 75, 77, 78, 85, 87, 92, 96, 99, 101, 103, 106, 108, 109, 110, 111, 112, 113, 114, 116, 118, 120, 122, 123, 124, 127], 
    'layer_37': [0, 1, 2, 7, 12, 13, 15, 16, 19, 20, 23, 24, 25, 26, 28, 31, 32, 41, 43, 44, 49, 52, 57, 58, 60, 61, 62, 63, 66, 69, 71, 72, 73, 74, 75, 78, 79, 81, 82, 84, 86, 89, 91, 92, 93, 95, 98, 101, 102, 103, 104, 105, 107, 109, 111, 112, 113, 114, 118, 119, 121, 123, 124, 127], 
    'layer_38': [2, 5, 7, 11, 14, 16, 17, 18, 19, 20, 22, 23, 26, 27, 28, 29, 32, 33, 40, 43, 44, 46, 47, 49, 50, 51, 52, 59, 60, 61, 62, 64, 70, 71, 73, 76, 79, 80, 81, 82, 84, 86, 89, 90, 91, 92, 93, 96, 97, 99, 100, 101, 103, 105, 107, 110, 111, 114, 115, 118, 119, 125, 126, 127], 
    'layer_39': [0, 2, 5, 8, 10, 13, 16, 17, 20, 22, 24, 25, 32, 34, 36, 37, 41, 44, 45, 49, 50, 51, 52, 54, 55, 56, 57, 59, 60, 61, 63, 64, 69, 70, 72, 77, 79, 80, 84, 85, 87, 88, 89, 90, 91, 96, 98, 100, 101, 103, 105, 106, 107, 108, 109, 110, 111, 112, 115, 118, 121, 124, 126, 127], 
    'layer_40': [2, 3, 4, 7, 11, 12, 13, 15, 17, 20, 22, 26, 27, 28, 29, 33, 34, 35, 39, 40, 44, 46, 50, 51, 52, 53, 54, 55, 60, 62, 63, 64, 65, 70, 71, 73, 74, 75, 77, 78, 79, 81, 82, 83, 87, 89, 91, 92, 95, 100, 103, 105, 108, 109, 110, 111, 112, 113, 114, 115, 118, 119, 121, 123], 
    'layer_41': [0, 1, 2, 5, 6, 10, 11, 13, 14, 15, 17, 18, 20, 21, 28, 30, 35, 36, 38, 39, 42, 45, 46, 48, 49, 51, 52, 53, 54, 55, 56, 58, 61, 63, 64, 65, 66, 68, 69, 73, 74, 75, 76, 78, 81, 84, 85, 87, 88, 89, 90, 92, 93, 97, 99, 100, 103, 109, 112, 115, 118, 119, 124, 126], 
    'layer_42': [2, 4, 6, 8, 16, 18, 20, 21, 22, 25, 27, 28, 30, 32, 33, 37, 38, 39, 41, 42, 43, 46, 49, 52, 55, 56, 59, 61, 64, 65, 66, 68, 69, 70, 73, 74, 75, 77, 78, 86, 88, 90, 91, 92, 93, 95, 96, 98, 100, 101, 102, 104, 106, 109, 113, 114, 115, 116, 119, 120, 123, 125, 126, 127], 
    'layer_43': [0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 15, 16, 17, 18, 19, 21, 24, 28, 29, 30, 31, 32, 37, 39, 41, 44, 47, 49, 51, 53, 55, 56, 60, 61, 62, 65, 66, 68, 69, 71, 72, 74, 75, 77, 78, 79, 81, 83, 88, 91, 94, 96, 98, 99, 104, 108, 111, 117, 118, 121, 122, 123, 125], 
    'layer_44': [3, 5, 8, 9, 11, 12, 13, 23, 24, 25, 26, 27, 29, 31, 33, 35, 37, 41, 42, 44, 45, 47, 48, 51, 52, 53, 54, 56, 57, 58, 60, 62, 63, 64, 65, 66, 67, 68, 71, 73, 76, 80, 82, 84, 88, 90, 94, 95, 99, 100, 101, 102, 103, 107, 109, 110, 111, 113, 114, 118, 121, 122, 125, 127], 
    'layer_45': [0, 2, 5, 12, 16, 17, 19, 20, 21, 26, 28, 29, 31, 32, 34, 41, 42, 43, 46, 47, 48, 51, 53, 58, 64, 65, 66, 67, 71, 72, 73, 76, 77, 78, 81, 82, 83, 85, 86, 87, 88, 90, 92, 93, 94, 97, 98, 101, 102, 104, 105, 107, 109, 111, 112, 113, 116, 117, 119, 121, 123, 124, 126, 127], 
    'layer_46': [0, 1, 3, 5, 7, 8, 10, 11, 13, 17, 20, 22, 26, 28, 29, 30, 31, 33, 34, 35, 37, 38, 39, 43, 44, 45, 46, 48, 49, 51, 54, 61, 62, 63, 66, 67, 68, 71, 74, 77, 79, 81, 82, 84, 88, 89, 92, 96, 97, 99, 100, 101, 102, 105, 107, 109, 110, 111, 114, 122, 123, 124, 125, 126], 
    'layer_47': [0, 2, 6, 8, 9, 11, 12, 14, 15, 17, 19, 20, 21, 23, 26, 27, 31, 32, 34, 35, 36, 37, 39, 42, 44, 46, 47, 48, 52, 53, 54, 55, 57, 61, 63, 66, 72, 73, 74, 78, 79, 80, 82, 83, 84, 88, 90, 93, 94, 95, 105, 108, 109, 110, 111, 112, 114, 117, 119, 120, 121, 123, 124, 127]
    }

# ========================================================================================================================= #
# ======================================================== 加载模型 ======================================================== #
# ========================================================================================================================= #
MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/"
SAVE_PATH = "./qwen3_omni_saved"  # 自定义保存路径
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    dtype="auto",
    # device_map="auto",
    attn_implementation="flash_attention_2",
    trust_remote_code=True,
)

# ========================================================================================================================= #
# ======================================================== 推理部分 ======================================================== #
# ========================================================================================================================= #
processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cars.jpg"},
            {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cough.wav"},
            {"type": "text", "text": "What can you see and hear? Answer in one short sentence."}
        ],
    },
]

# Set whether to use audio in video
USE_AUDIO_IN_VIDEO = True

# Preparation for inference
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs = processor(text=text, 
                   audio=audios, 
                   images=images, 
                   videos=videos, 
                   return_tensors="pt", 
                   padding=True, 
                   use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs = inputs.to(model.device).to(model.dtype)
print('inputs : {}'.format(inputs))

# 第一次推理
# text_ids, audio = model.generate(**inputs, 
#                                  speaker="Ethan", 
#                                  thinker_return_dict_in_generate=True,
#                                  use_audio_in_video=USE_AUDIO_IN_VIDEO)

# text = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :],
#                               skip_special_tokens=True,
#                               clean_up_tokenization_spaces=False)
# print("第一次推理结果:", text)
# if audio is not None:
#     sf.write(
#         "output_before_pruning.wav",
#         audio.reshape(-1).detach().cpu().numpy(),
#         samplerate=24000,
#     )
# print('000 model : {}'.format(model))
# ========================================================================================================================= #
# ======================================================== 改进的剪枝部分 ================================================== #
# ========================================================================================================================= #
# ========================================================================================================================= #
# ======================================================== 改进的剪枝部分 ================================================== #
# ========================================================================================================================= #
# 获取 thinker 文本模型
thinker_text_model = model.thinker.model
experts_per_layer = 64

print("改进的MoE剪枝：从原始gate中提取对应专家的权重子集...")

def prune_moe_layer_with_weight_extraction(layer, selected_indices, layer_idx):
    """修正的剪枝函数：包含专家重排序和路由器重新初始化"""
    
    if not hasattr(layer, 'mlp') or not hasattr(layer.mlp, 'experts'):
        return False
    
    original_experts = layer.mlp.experts
    num_original_experts = len(original_experts)
    
    # if num_original_experts <= experts_per_layer:
    #     print(f"Layer {layer_idx}: 已有 {num_original_experts} 个expert，跳过剪枝")
    #     return False
    
    print(f"Layer {layer_idx}: 从 {num_original_experts} 个expert剪枝到 {experts_per_layer} 个")
    
    # 1. 对选中的索引进行排序并建立映射关系
    sorted_indices = sorted(selected_indices)
    
    # 建立新旧专家索引映射表
    expert_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    print(f"  专家映射关系: {expert_mapping}")
    
    # 2. 创建新的专家列表（按排序后的索引）
    new_experts_list = []
    for old_idx in sorted_indices:
        if old_idx < num_original_experts:
            new_experts_list.append(original_experts[old_idx])
        else:
            print(f"警告：Layer {layer_idx} 的expert索引 {old_idx} 超出范围")
            return False
    
    # 3. 替换experts属性
    layer.mlp.experts = torch.nn.ModuleList(new_experts_list)
    layer.mlp.num_experts = experts_per_layer
    
    # 4. 修正路由器权重提取逻辑
    original_gate = layer.mlp.gate
    print('000 layer.mlp.gate.weight mean : {}'.format(layer.mlp.gate.weight.mean()))
    original_gate_device = original_gate.weight.device
    original_gate_dtype = original_gate.weight.dtype
    
    print(f"  原始gate权重形状: {original_gate.weight.shape}")
    
    # 更准确的权重形状判断
    if original_gate.weight.shape[0] == num_original_experts:
        # 形状为 [num_original_experts, hidden_size]
        new_gate_weight = original_gate.weight.index_select(
            dim=0,  # 按专家维度选择
            index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
        )
        
        if original_gate.bias is not None:
            new_gate_bias = original_gate.bias.index_select(
                dim=0,
                index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
            )
    else:
        # 形状为 [hidden_size, num_original_experts]
        new_gate_weight = original_gate.weight.index_select(
            dim=1,  # 按专家维度选择
            index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
        )
        
        if original_gate.bias is not None:
            new_gate_bias = original_gate.bias.index_select(
                dim=0,
                index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
            )
    
    # 5. 重新初始化路由器（关键修正）
    new_gate = torch.nn.Linear(
        original_gate.in_features,
        experts_per_layer,
        bias=original_gate.bias is not None
    ).to(device=original_gate_device, dtype=original_gate_dtype)
    
    # 6. 使用提取的权重初始化新路由器
    with torch.no_grad():
        # 确保权重形状匹配
        if new_gate_weight.shape != new_gate.weight.shape:
            # 如果需要转置
            if (new_gate_weight.shape[0] == experts_per_layer and 
                new_gate_weight.shape[1] == original_gate.in_features):
                new_gate_weight = new_gate_weight.t()
        
        new_gate.weight.data = new_gate_weight
        if original_gate.bias is not None:
            new_gate.bias.data = new_gate_bias
    
    # 7. 替换gate层
    layer.mlp.gate = new_gate
    print('111 layer.mlp.gate.weight mean : {}'.format(layer.mlp.gate.weight.mean()))
    # print(1/0)
    
    # 8. 保存映射关系供后续使用
    layer.mlp.expert_mapping = expert_mapping
    
    print(f"  ✅ Layer {layer_idx} 剪枝完成")
    print(f"    专家数量: {len(layer.mlp.experts)}")
    print(f"    Gate权重形状: {layer.mlp.gate.weight.shape}")
    
    return True

def verify_pruning_results(model, all_layers_expert_usage):
    """验证剪枝结果"""
    print("\n验证剪枝结果...")
    
    thinker_text_model = model.thinker.model
    all_correct = True
    
    for layer_idx, layer in enumerate(thinker_text_model.layers):
        layer_key = f'layer_{layer_idx}'
        
        if layer_key in all_layers_expert_usage:
            if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
                selected_indices = all_layers_expert_usage[layer_key]
                expected_experts = len(selected_indices)
                actual_experts = len(layer.mlp.experts)
                gate_output_dim = layer.mlp.gate.out_features
                
                print(f"Layer {layer_idx}:")
                print(f"  专家数量: {actual_experts} (期望: {expected_experts})")
                print(f"  Gate输出维度: {gate_output_dim} (期望: {expected_experts})")
                
                if actual_experts == expected_experts and gate_output_dim == expected_experts:
                    print("  ✅ 专家数量和gate维度匹配")
                else:
                    print("  ❌ 专家数量或gate维度不匹配")
                    all_correct = False
            else:
                print(f"Layer {layer_idx}: 无MoE层结构")
                all_correct = False
    
    return all_correct

# 执行剪枝
successful_prunes = 0
total_layers = len(thinker_text_model.layers)

for layer_idx, layer in enumerate(thinker_text_model.layers):
    layer_key = f'layer_{layer_idx}'
    
    if layer_key in all_layers_expert_usage:
        selected_indices = all_layers_expert_usage[layer_key]
        success = prune_moe_layer_with_weight_extraction(layer, selected_indices, layer_idx)
        
        if success:
            successful_prunes += 1
        else:
            print(f"Layer {layer_idx}: 剪枝失败或跳过")
    else:
        print(f"Layer {layer_idx}: 无使用数据，跳过")

print(f"\n剪枝完成统计:")
print(f"  总层数: {total_layers}")
print(f"  成功剪枝: {successful_prunes}")
print(f"  跳过层数: {total_layers - successful_prunes}")

# 验证剪枝结果
if verify_pruning_results(model, all_layers_expert_usage):
    print("✅ 剪枝验证通过")
else:
    print("❌ 剪枝验证失败")

# 更新模型配置
print("\n更新模型配置...")
model.config.num_experts = experts_per_layer
if hasattr(model.config, 'thinker_config'):
    # 正确的路径：thinker_config.text_config
    model.config.thinker_config.text_config.num_experts = experts_per_layer
    # 同时更新每个token选择的专家数量
    model.config.thinker_config.text_config.num_experts_per_tok = min(
        model.config.thinker_config.text_config.num_experts_per_tok, experts_per_layer
    )
    print("✅ thinker_config配置已更新")

print("MoE剪枝完成！专家权重已从原始gate中精确提取。")

# ========================================================================================================================= #
# ======================================================== 保存模型 ======================================================== #
# ========================================================================================================================= #
print("保存剪枝后的模型...")

# 确保保存目录存在
os.makedirs(SAVE_PATH, exist_ok=True)

# 保存模型
model.save_pretrained(SAVE_PATH)
print(f"✅ 模型已保存到: {SAVE_PATH}")

# 保存processor
processor.save_pretrained(SAVE_PATH)
print(f"✅ Processor已保存到: {SAVE_PATH}")

# ========================================================================================================================= #
# ======================================================== 再次推理 ======================================================== #
# ========================================================================================================================= #

print("使用剪枝后的模型进行推理...")
processor_purn = Qwen3OmniMoeProcessor.from_pretrained(SAVE_PATH)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cars.jpg"},
            {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cough.wav"},
            {"type": "text", "text": "What can you see and hear? Answer in one short sentence."}
        ],
    },
]

# Set whether to use audio in video
USE_AUDIO_IN_VIDEO = True

# Preparation for inference
text_purn = processor_purn.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs_purn = processor_purn(text=text_purn, 
                   audio=audios, 
                   images=images, 
                   videos=videos, 
                   return_tensors="pt", 
                   padding=True, 
                   use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs_purn = inputs_purn.to(model.device).to(model.dtype)
print('inputs_purn : {}'.format(inputs_purn))

# 确保输入在正确的设备上
# inputs = inputs.to(model.device).to(model.dtype)

# # 使用剪枝后的模型进行推理
# text_ids, audio = model.generate(**inputs, 
#                                  speaker="Ethan", 
#                                  thinker_return_dict_in_generate=True,
#                                  use_audio_in_video=USE_AUDIO_IN_VIDEO,
#                                  max_new_tokens=128)

# text = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :],
#                               skip_special_tokens=True,
#                               clean_up_tokenization_spaces=False)
# print("剪枝后推理结果:", text)

# if audio is not None:
#     sf.write(
#         "output_after_pruning.wav",
#         audio.reshape(-1).detach().cpu().numpy(),
#         samplerate=24000,
#     )
#     print("音频已保存为 output_after_pruning.wav")

# print("推理完成！")


# ========================================================================================================================= #
# ======================================================== diff inputs ======================================================== #
# ========================================================================================================================= #
diff_inputs = abs(inputs['input_ids'] - inputs_purn['input_ids']).sum()
print('diff_inputs : {}'.format(diff_inputs))

diff_attention_mask = abs(inputs['attention_mask'] - inputs_purn['attention_mask']).sum()
print('diff_attention_mask : {}'.format(diff_attention_mask))

diff_pixel_values = abs(inputs['pixel_values'] - inputs_purn['pixel_values']).sum()
print('diff_pixel_values : {}'.format(diff_pixel_values))

diff_image_grid_thw = abs(inputs['image_grid_thw'] - inputs_purn['image_grid_thw']).sum()
print('diff_image_grid_thw : {}'.format(diff_image_grid_thw))

diff_feature_attention_mask = abs(inputs['feature_attention_mask'] - inputs_purn['feature_attention_mask']).sum()
print('diff_feature_attention_mask : {}'.format(diff_feature_attention_mask))

diff_input_features = abs(inputs['input_features'] - inputs_purn['input_features']).sum()
print('diff_input_features : {}'.format(diff_input_features))

