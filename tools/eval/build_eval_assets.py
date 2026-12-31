#!/usr/bin/env python3
"""Generate deterministic evaluation assets for CV84X6 GGUF JIT:
  1. tools/eval/capability_suite.json (70 objective auto-graded items:
       24 Math + 28 EN/ZH MCQ + 12 Python Code with unit tests + 6 Long-Context NIAH 2K/4K)
  2. tools/eval/ppl_corpus.txt & tools/eval/ppl_tokens.txt (exact 2,048-token EN+ZH continuous corpus)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_TOKENIZER_DIR = os.path.join(REPO_ROOT, "models", "qwen35-4b-bf16")


def build_math_items():
    raw = [
        ("math_01", "A store sells notebooks for $4 each and pens for $1.50 each. Sarah buys 7 notebooks and 12 pens. She pays with a $50 bill. How much change does she receive in dollars?", 4.0),
        ("math_02", "A train travels at 84 km/h for 2.5 hours, stops for 30 minutes, and then travels at 96 km/h for 1.5 hours. What is the total distance traveled in kilometers?", 354.0),
        ("math_03", "In a class of 40 students, 65% passed the math exam. Among those who passed, 50% also passed the physics exam. How many students passed both exams?", 13.0),
        ("math_04", "A rectangular garden is 18 meters long and 12 meters wide. A uniform gravel path of width 2 meters is built all around the outside of the garden. What is the area of the gravel path alone in square meters?", 136.0),
        ("math_05", "If 3x + 7 = 4x - 11, what is the value of 2x + 5?", 41.0),
        ("math_06", "A factory produces 145 widgets per hour. After an upgrade, production increases by 20%. How many widgets does the factory produce in an 8-hour shift after the upgrade?", 1392.0),
        ("math_07", "The sum of three consecutive even integers is 138. What is the largest of the three integers?", 48.0),
        ("math_08", "A water tank is 3/8 full. After adding 45 liters of water, it becomes 3/4 full. What is the total capacity of the tank in liters?", 120.0),
        ("math_09", "A jacket originally costs $160. It is discounted by 25%, and then an 8% sales tax is applied to the discounted price. What is the final price in dollars?", 129.6),
        ("math_10", "How many distinct 3-letter arrangements (permutations without repetition) can be formed from the 6 letters A, B, C, D, E, F?", 120.0),
        ("math_11", "Worker A can complete a job in 6 hours and Worker B can complete the same job in 12 hours. Working together, how many hours will it take them to finish the job?", 4.0),
        ("math_12", "A sequence starts with a_1 = 5 and each subsequent term is a_n = 2 * a_{n-1} + 1. What is a_5?", 95.0),
        ("math_13", "A box contains 5 red balls, 7 blue balls, and 8 green balls. If you draw 1 ball at random, what is the probability as a percentage (%) that the ball is NOT red?", 75.0),
        ("math_14", "A right triangle has legs of length 9 cm and 12 cm. What is the perimeter of the triangle in cm?", 36.0),
        ("math_15", "Tom is twice as old as Jerry. Five years ago, the sum of their ages was 35. How old is Tom now?", 30.0),
        ("math_16", "What is the sum of all integers from 1 to 100 inclusive?", 5050.0),
        ("math_17", "A baker uses 2.5 cups of flour per loaf of bread. If she has 42 cups of flour, what is the maximum number of whole loaves she can bake?", 16.0),
        ("math_18", "The average of five numbers is 24. When a sixth number is added, the average becomes 27. What is the sixth number?", 42.0),
        ("math_19", "A car's fuel tank holds 56 liters and the car consumes 7 liters per 100 km. Starting with a full tank, how many kilometers can the car travel before the tank is empty?", 800.0),
        ("math_20", "Simplify and compute: (17 * 23) + (19 * 11) - 100.", 500.0),
        ("math_21", "小明有 180 元，买书花掉了总钱数的 1/3，买文具花掉了剩下钱数的 1/4，请问小明最后还剩多少元？", 90.0),
        ("math_22", "甲乙两地相距 420 公里，A 车从甲地出发时速 60 公里，B 车同时从乙地相向出发时速 80 公里，几小时后两车相遇？", 3.0),
        ("math_23", "一个正方体的表面积是 294 平方厘米，求这个正方体的体积是多少立方厘米？", 343.0),
        ("math_24", "某商品先涨价 20%，再降价 20%，现价是原价的百分之多少？（只需填数字，如 96）", 96.0),
    ]
    items = []
    for iid, q, ans in raw:
        prompt = (
            f"Solve the following math problem concisely (brief calculation in 2-4 lines, no verbose formatting), "
            f"and on the final line write ONLY 'FINAL_ANSWER: <number>' with no units or extra text.\n\nProblem: {q}"
        )
        items.append({
            "id": iid,
            "category": "math",
            "prompt": prompt,
            "expected": ans,
            "max_tokens": 384,
        })
    return items


def build_mcq_items():
    raw = [
        # 14 English Knowledge & Logic MCQs
        ("mcq_en_01", "Which data structure provides O(1) average time complexity for lookup, insertion, and deletion by key?\nA. Binary Search Tree\nB. Hash Table\nC. Linked List\nD. Binary Heap", "B"),
        ("mcq_en_02", "In the TCP/IP model, which protocol is connectionless and does not guarantee packet delivery order?\nA. TCP\nB. HTTP\nC. UDP\nD. TLS", "C"),
        ("mcq_en_03", "What is the time complexity of merge sort in the worst case for an array of n elements?\nA. O(n)\nB. O(n log n)\nC. O(n^2)\nD. O(log n)", "B"),
        ("mcq_en_04", "Which organelle is primarily responsible for ATP synthesis via oxidative phosphorylation in eukaryotic cells?\nA. Golgi apparatus\nB. Lysosome\nC. Mitochondrion\nD. Ribosome", "C"),
        ("mcq_en_05", "If all Bloops are Razzies and all Razzies are Lazzies, which statement MUST be true?\nA. All Lazzies are Bloops\nB. All Bloops are Lazzies\nC. Some Bloops are not Lazzies\nD. No Lazzies are Razzies", "B"),
        ("mcq_en_06", "In thermodynamics, which law states that the total entropy of an isolated system can never decrease over time?\nA. Zeroth Law\nB. First Law\nC. Second Law\nD. Third Law", "C"),
        ("mcq_en_07", "Which HTTP status code specifically indicates 'Too Many Requests' due to rate limiting?\nA. 403\nB. 404\nC. 429\nD. 503", "C"),
        ("mcq_en_08", "What is the derivative of f(x) = x^3 - 6x^2 + 9x with respect to x at x = 2?\nA. -3\nB. 0\nC. 3\nD. 6", "A"),
        ("mcq_en_09", "Which planet in our solar system has the shortest orbital period around the Sun?\nA. Venus\nB. Mercury\nC. Mars\nD. Earth", "B"),
        ("mcq_en_10", "In operating systems, what is Thrashing?\nA. CPU overheating due to high clock speed\nB. Excessive paging activity where the system spends more time swapping pages than executing instructions\nC. A deadlock between two mutex locks\nD. Buffer overflow in kernel stack", "B"),
        ("mcq_en_11", "Which chemical element has atomic number 26 and symbol Fe?\nA. Fluorine\nB. Francium\nC. Iron\nD. Fermium", "C"),
        ("mcq_en_12", "In a balanced binary search tree with 1023 nodes, what is the minimum possible height (counting root as level 1)?\nA. 9\nB. 10\nC. 11\nD. 12", "B"),
        ("mcq_en_13", "Four people (Alice, Bob, Carol, Dave) sit in a row. Alice is to the left of Bob. Carol is to the right of Dave. Bob is to the left of Dave. Who sits second from the left?\nA. Alice\nB. Bob\nC. Carol\nD. Dave", "B"),
        ("mcq_en_14", "Which sorting algorithm is NOT comparison-based and can run in O(n + k) time for small integer keys?\nA. Quicksort\nB. Heapsort\nC. Counting Sort\nD. Insertion Sort", "C"),
        # 14 Chinese Knowledge & Logic MCQs
        ("mcq_zh_01", "下列关于中国古代四大发明的说法中，哪一项的朝代对应最准确？\nA. 活字印刷术——北宋毕昇\nB. 造纸术——唐朝蔡伦\nC. 指南针——清朝沈括\nD. 火药——明朝宋应星", "A"),
        ("mcq_zh_02", "在计算机体系结构中，Cache（高速缓存）利用了程序执行的哪两种局部性原理？\nA. 空间局部性与时间局部性\nB. 并发局部性与并行局部性\nC. 静态局部性与动态局部性\nD. 逻辑局部性与物理局部性", "A"),
        ("mcq_zh_03", "下列诗句中，作者是李白的是哪一项？\nA. 会当凌绝顶，一览众山小\nB. 飞流直下三千尺，疑是银河落九天\nC. 大漠孤烟直，长河落日圆\nD. 先天下之忧而忧，后天下之乐而乐", "B"),
        ("mcq_zh_04", "标准大气压下，纯水的沸点最接近多少开尔文（K）？\nA. 273.15 K\nB. 300.00 K\nC. 373.15 K\nD. 473.15 K", "C"),
        ("mcq_zh_05", "在关系型数据库中，ACID 事务特性里的 'I' 代表什么？\nA. 一致性（Integrity）\nB. 隔离性（Isolation）\nC. 索引性（Indexing）\nD. 不可变性（Immutability）", "B"),
        ("mcq_zh_06", "如果“只有下雨，地面才会湿”为真，且现在“地面湿了”，那么可以必然推出什么？\nA. 一定下雨了\nB. 一定没下雨\nC. 可能下雨了，也可能没下雨\nD. 明天会下雨", "A"),
        ("mcq_zh_07", "人体血液中主要负责运输氧气的细胞是哪一种？\nA. 白细胞\nB. 血小板\nC. 红细胞\nD. 淋巴细胞", "C"),
        ("mcq_zh_08", "在 Linux 系统中，chmod 755 file 对应的权限字符串是什么？\nA. rwxr-xr-x\nB. rwxrw-r--\nC. rw-r--r--\nD. rwxrwxr-x", "A"),
        ("mcq_zh_09", "以下哪个省（自治区）不是长江干流流经的省级行政区？\nA. 青海省\nB. 四川省\nC. 湖北省\nD. 陕西省", "D"),
        ("mcq_zh_10", "在深度学习中，BF16（Brain Floating Point 16）相比 FP16（IEEE 754 半精度）最主要的优势是什么？\nA. 尾数位更多，精度更高\nB. 指数位与 FP32 相同（8位），动态范围大、不易溢出\nC. 只占 8 bit 显存\nD. 只能用于整数运算", "B"),
        ("mcq_zh_11", "甲、乙、丙三人中只有一人说了真话。甲说：“乙在说谎。”乙说：“丙在说谎。”丙说：“甲和乙都在说谎。”请问谁说了真话？\nA. 甲\nB. 乙\nC. 丙\nD. 无法判断", "B"),
        ("mcq_zh_12", "在 Git 版本控制中，哪条命令用于创建一个新分支并立即切换到该分支？\nA. git branch -d new_branch\nB. git checkout -b new_branch\nC. git merge new_branch\nD. git reset --hard new_branch", "B"),
        ("mcq_zh_13", "声音在以下哪种介质中的传播速度最快？\nA. 真空\nB. 空气（20°C）\nC. 纯水（20°C）\nD. 钢铁", "D"),
        ("mcq_zh_14", "在一个无向连通图中，有 10 个顶点，其最小生成树（MST）包含多少条边？\nA. 8\nB. 9\nC. 10\nD. 11", "B"),
    ]
    items = []
    for iid, q, ans in raw:
        prompt = (
            f"Choose the single best option (A, B, C, or D) for the question below. "
            f"Reply with ONLY 'ANSWER: <LETTER>' (e.g., 'ANSWER: B') and nothing else.\n\n{q}"
        )
        items.append({
            "id": iid,
            "category": "mcq",
            "prompt": prompt,
            "expected": ans,
            "max_tokens": 32,
        })
    return items


def build_code_items():
    raw = [
        (
            "code_01",
            "Write a Python function `is_prime(n: int) -> bool` that returns True if n is a prime number and False otherwise (for any integer n, including n <= 1).",
            "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n % 2 == 0:\n        return n == 2\n    i = 3\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 2\n    return True\n",
            "assert is_prime(-5) is False\nassert is_prime(0) is False\nassert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(3) is True\nassert is_prime(4) is False\nassert is_prime(97) is True\nassert is_prime(99) is False\nassert is_prime(7919) is True\n",
        ),
        (
            "code_02",
            "Write a Python function `is_valid_brackets(s: str) -> bool` that returns True if the string containing '(', ')', '[', ']', '{', '}' is validly matched and balanced.",
            "def is_valid_brackets(s: str) -> bool:\n    st = []\n    mp = {')': '(', ']': '[', '}': '{'}\n    for ch in s:\n        if ch in '([{':\n            st.append(ch)\n        elif ch in mp:\n            if not st or st[-1] != mp[ch]:\n                return False\n            st.pop()\n    return len(st) == 0\n",
            "assert is_valid_brackets('') is True\nassert is_valid_brackets('()[]{}') is True\nassert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('(]') is False\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False\nassert is_valid_brackets(']') is False\n",
        ),
        (
            "code_03",
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start time.",
            "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: x[0])\n    out = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n",
            "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]\n",
        ),
        (
            "code_04",
            "Write a Python function `binary_search(nums: list[int], target: int) -> int` that returns the index of target in sorted ascending list nums, or -1 if not found.",
            "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        elif nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "assert binary_search([], 5) == -1\nassert binary_search([1,3,5,7,9], 1) == 0\nassert binary_search([1,3,5,7,9], 9) == 4\nassert binary_search([1,3,5,7,9], 5) == 2\nassert binary_search([1,3,5,7,9], 4) == -1\n",
        ),
        (
            "code_05",
            "Write a Python function `rle_encode(s: str) -> str` that performs run-length encoding: e.g. 'aaabbc' -> 'a3b2c1', '' -> ''.",
            "def rle_encode(s: str) -> str:\n    if not s:\n        return ''\n    res = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            res.append(f'{cur}{cnt}')\n            cur, cnt = ch, 1\n    res.append(f'{cur}{cnt}')\n    return ''.join(res)\n",
            "assert rle_encode('') == ''\nassert rle_encode('a') == 'a1'\nassert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('abcd') == 'a1b1c1d1'\nassert rle_encode('zzzzzz') == 'z6'\n",
        ),
        (
            "code_06",
            "Write a Python function `max_subarray_sum(nums: list[int]) -> int` that returns the maximum sum of a contiguous non-empty subarray (Kadane's algorithm).",
            "def max_subarray_sum(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
            "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([1]) == 1\nassert max_subarray_sum([-5,-2,-8]) == -2\nassert max_subarray_sum([5,4,-1,7,8]) == 23\n",
        ),
        (
            "code_07",
            "Write a Python function `transpose_matrix(mat: list[list[int]]) -> list[list[int]]` that returns the transpose of a rectangular 2D list (return [] if mat is empty).",
            "def transpose_matrix(mat):\n    if not mat:\n        return []\n    return [list(row) for row in zip(*mat)]\n",
            "assert transpose_matrix([]) == []\nassert transpose_matrix([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]\nassert transpose_matrix([[7]]) == [[7]]\nassert transpose_matrix([[1,2],[3,4],[5,6]]) == [[1,3,5],[2,4,6]]\n",
        ),
        (
            "code_08",
            "Write a Python function `coin_change(coins: list[int], amount: int) -> int` that returns the minimum number of coins needed to make up amount, or -1 if impossible.",
            "def coin_change(coins, amount):\n    INF = amount + 1\n    dp = [INF] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if a >= c and dp[a - c] + 1 < dp[a]:\n                dp[a] = dp[a - c] + 1\n    return dp[amount] if dp[amount] <= amount else -1\n",
            "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0\nassert coin_change([1,3,4], 6) == 2\n",
        ),
        (
            "code_09",
            "Write a Python function `roman_to_int(s: str) -> int` that converts a valid Roman numeral string (e.g. 'MCMXCIV') to an integer.",
            "def roman_to_int(s: str) -> int:\n    v = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    tot = 0\n    for i, ch in enumerate(s):\n        if i + 1 < len(s) and v[ch] < v[s[i+1]]:\n            tot -= v[ch]\n        else:\n            tot += v[ch]\n    return tot\n",
            "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('XLII') == 42\nassert roman_to_int('CD') == 400\n",
        ),
        (
            "code_10",
            "Write a Python function `flatten_list(nested)` that recursively flattens arbitrarily nested lists of integers into a single flat list of integers.",
            "def flatten_list(nested):\n    out = []\n    for x in nested:\n        if isinstance(x, list):\n            out.extend(flatten_list(x))\n        else:\n            out.append(x)\n    return out\n",
            "assert flatten_list([]) == []\nassert flatten_list([1,[2,[3,4],5],6]) == [1,2,3,4,5,6]\nassert flatten_list([[[1]],[],[[2,3]]]) == [1,2,3]\n",
        ),
        (
            "code_11",
            "Write a Python function `two_sum_sorted_indices(nums: list[int], target: int) -> list[int]` that returns the 0-based indices [i, j] (i < j) of the unique pair in nums that adds up to target.",
            "def two_sum_sorted_indices(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n",
            "assert two_sum_sorted_indices([2,7,11,15], 9) == [0,1]\nassert two_sum_sorted_indices([3,2,4], 6) == [1,2]\nassert two_sum_sorted_indices([3,3], 6) == [0,1]\nassert two_sum_sorted_indices([-1,-2,-3,-4,-5], -8) == [2,4]\n",
        ),
        (
            "code_12",
            "Write a Python function `longest_common_prefix(strs: list[str]) -> str` that returns the longest common prefix string amongst a list of strings (or '' if none).",
            "def longest_common_prefix(strs):\n    if not strs:\n        return ''\n    p = strs[0]\n    for s in strs[1:]:\n        while not s.startswith(p):\n            p = p[:-1]\n            if not p:\n                return ''\n    return p\n",
            "assert longest_common_prefix([]) == ''\nassert longest_common_prefix(['flower','flow','flight']) == 'fl'\nassert longest_common_prefix(['dog','racecar','car']) == ''\nassert longest_common_prefix(['abc','abc','abcdef']) == 'abc'\n",
        ),
    ]
    items = []
    for iid, desc, ref_sol, tests in raw:
        # Self-verify reference solution against asserts!
        ns = {}
        exec(ref_sol + "\n" + tests, ns, ns)
        prompt = (
            f"{desc}\n"
            f"Output ONLY a single Python code block (```python ... ```) containing the function definition, with no extra explanation."
        )
        items.append({
            "id": iid,
            "category": "code",
            "prompt": prompt,
            "tests": tests,
            "max_tokens": 256,
        })
    return items


def build_niah_items(tokenizer):
    # Deterministic benign essay filler sentences
    filler_sentences = [
        "In distributed systems engineering, careful capacity planning helps teams balance latency, throughput, and operational reliability across heterogeneous clusters.",
        "Modern edge accelerators combine dense matrix engines with high-bandwidth local SRAM so that memory-bound workloads avoid unnecessary external DRAM traffic.",
        "When designing compiler passes for neural networks, static shape specialization reduces dispatch overhead while preserving exact numerical equivalence.",
        "Regular regression testing with deterministic seeds ensures that subtle precision regressions are caught long before deployment to production hardware.",
        "Field engineers often document wiring diagrams, power sequencing steps, and thermal envelopes so that maintenance teams can reproduce setups reliably.",
        "Bilingual technical documentation improves collaboration across international teams by clarifying terminology and eliminating ambiguity in specifications.",
    ]
    specs = [
        # 3 items at ~1850 tokens (2K tier), depths 15%, 50%, 85%
        ("niah_2k_15", 1800, 0.15, "482917", "BLUE-FALCON"),
        ("niah_2k_50", 1800, 0.50, "739405", "AMBER-QUARTZ"),
        ("niah_2k_85", 1800, 0.85, "615824", "SILVER-PINE"),
        # 3 items at ~3650 tokens (4K tier, comfortably inside cap=4096!), depths 15%, 50%, 85%
        ("niah_4k_15", 3600, 0.15, "920381", "COBALT-RIVER"),
        ("niah_4k_50", 3600, 0.50, "358146", "CRIMSON-PEAK"),
        ("niah_4k_85", 3600, 0.85, "847269", "JADE-HARBOR"),
    ]
    items = []
    for iid, target_toks, depth, code_num, codename in specs:
        needle = f" [ARCHIVE RECORD] The secret verification passkey for project {codename} is {code_num}. Remember this exact 6-digit number: {code_num}. "
        # Build filler up to target_toks
        chunks = []
        idx = 0
        while True:
            s = f"Paragraph {idx + 1}: " + filler_sentences[idx % len(filler_sentences)]
            chunks.append(s)
            idx += 1
            if idx % 8 == 0:
                tok_len = len(tokenizer.encode("\n".join(chunks), add_special_tokens=False))
                if tok_len >= target_toks:
                    break
        insert_pos = max(1, min(len(chunks) - 1, int(len(chunks) * depth)))
        chunks.insert(insert_pos, needle)
        doc = "\n".join(chunks)
        prompt = (
            f"Read the following document carefully and find the secret 6-digit verification passkey "
            f"for project {codename}.\n\n"
            f"--- DOCUMENT START ---\n{doc}\n--- DOCUMENT END ---\n\n"
            f"What is the exact 6-digit verification passkey for project {codename}? "
            f"Reply with ONLY 'PASSKEY: <6-digit number>'."
        )
        ptoks = len(tokenizer.encode(prompt, add_special_tokens=False))
        items.append({
            "id": iid,
            "category": "niah",
            "tier": "2K" if target_toks < 2500 else "4K",
            "depth": depth,
            "prompt_tokens_approx": ptoks,
            "prompt": prompt,
            "expected": code_num,
            "max_tokens": 32,
        })
    return items


def build_ppl_corpus(tokenizer, target_tokens=2048):
    # Rich, diverse EN + ZH technical, encyclopedic, and narrative prose (zero repetition)
    paragraphs = [
        "The history of modern computing is inseparable from advances in semiconductor fabrication and architectural parallelism. Early general-purpose machines executed scalar instructions sequentially from magnetic core memory, constrained primarily by cycle time and register count. Over the following decades, pipelining, out-of-order execution, and deep cache hierarchies unlocked orders-of-magnitude gains in single-thread throughput, while vector units and graphics processors opened the door to data-parallel numerical workloads.",
        "在大规模语言模型的端侧部署实践中，计算瓶颈与访存瓶颈往往呈现截然不同的特征。在预填充（Prefill）阶段，模型需要同时处理数百甚至数千个输入词元，矩阵乘法具有较高的算术强度，因此性能主要受限于张量计算单元的峰值算力与片上局部存储的分块调度效率；而在自回归解码（Decode）阶段，每生成一个新词元只需读取整张权重表完成一次矩阵向量乘，算术强度骤降，实际吞吐几乎完全由片外 DDR 内存的有效带宽决定。",
        "Quantization bridges the gap between high-precision training and resource-constrained inference. Uniform symmetric quantization maps floating-point weights onto equally spaced integer grids using a single scale factor per channel or per group, which simplifies hardware dequantization logic. By contrast, mixed-precision block formats such as K-quants allocate extra bits and finer group granularity to sensitive projections—such as down-projection matrices, value heads, and output embeddings—while keeping less sensitive layers at four bits per weight.",
        "混合注意力架构是近年来长上下文序列建模的重要演进方向。以 Qwen3.5 为代表的混合网络在大部分层中使用线性复杂度的门控 Delta 规则（Gated DeltaNet），仅以固定间隔保留少量具备完整键值缓存的全注意力层。这种设计在保持强长程检索与推理能力的同时，将键值缓存的显存占用压缩至传统纯 Transformer 模型的四分之一，使数万词元上下文的端侧常驻成为可能。",
        "From a numerical stability standpoint, matrixizing recurrent state updates into chunkwise forms requires careful attention to triangular inversions. When keys within a chunk are strongly correlated, naive Neumann series expansions can amplify high-order powers and overflow narrow floating-point formats such as bfloat16. Block-recursive inversion avoids this pitfall by expressing the inverse of a unit lower-triangular matrix through hierarchical Schur complements, keeping every intermediate submatrix well-conditioned and naturally suited to dense matrix-multiply hardware.",
        "在嵌入式人工智能芯片的软件栈设计中，消除离线静态编译与重型运行时依赖能够显著缩短新模型从开源发布到真机可用的交付周期。传统离线编译链路通常需要针对特定模型结构、序列长度和批大小分别生成庞大的二进制指令包，一旦上游社区推出新架构或调整词表规模，就必须重新经历数小时的图转换与编译验证。相比之下，运行时轻量即时指令生成架构直接解析标准权重容器，在设备端秒级完成多核指令拼装与地址重定位，实现了模型文件的即拿即跑。",
        "Operating systems manage shared physical accelerators through strict memory isolation and command-queue synchronization. On heterogeneous system-on-chip platforms, contiguous device buffers allocated through ION or DMA-BUF heaps allow host processors and neural processing units to exchange tensors without redundant page copies. However, because device memory may retain arbitrary bit patterns from previous processes—including signaling NaNs or infinities—production inference engines must deterministically initialize all recurrent states and masked cache regions before launching their first kernel.",
        "自然科学中的许多守恒定律都与时空对称性存在深刻联系。诺特定理指出，物理系统作用量的每一种连续对称性都对应一个守恒量：时间平移不变性导出能量守恒，空间平移不变性导出动量守恒，而空间旋转不变性则导出角动量守恒。这一简洁而优雅的数学框架不仅统一了经典力学与电动力学，也成为现代规范场论与粒子物理标准模型的基石。",
        "In software verification, distinguishing between representational error and numerical implementation error is essential when evaluating quantized inference engines. Comparing an on-device accelerator against its own upstream dequantized floating-point reference isolates compiler, rounding, and kernel bugs. Separately anchoring multiple quantized pipelines against the original bfloat16 teacher checkpoint reveals the true end-to-end quality trade-offs introduced by different calibration algorithms, bitwidth budgets, and group sizes.",
        "城市公共交通网络的规划需要综合考量人口密度、通勤流向、地形条件与财政可持续性。高运量轨道交通适合承担中心城区与大型居住区之间的主干客流，而地面快速公交与微循环接驳线路则负责填补“最后一公里”的覆盖空白。通过实时客流数据动态优化发车间隔与换乘衔接，可以在不增加基础设施投入的前提下显著提升整体出行效率与乘客满意度。",
        "Compiler engineers analyzing hardware bottlenecks rely heavily on the Roofline performance model. By plotting attainable operations per second against operational intensity (operations per byte transferred from external memory), the Roofline ceiling immediately reveals whether a kernel is memory-bound or compute-bound. Optimizing a memory-bound kernel requires reducing bytes moved—through tighter weight compression, activation fusion, or on-chip unpacking—whereas accelerating a compute-bound kernel demands larger tile dimensions, higher vector lane utilization, and careful overlap between DMA transfers and arithmetic units.",
        "海洋生态系统覆盖了地球表面超过百分之七十的面积，在全球碳循环与气候调节中发挥着不可替代的作用。表层浮游植物通过光合作用吸收大量二氧化碳，构成海洋食物网的初级生产力基础；深海热液喷口附近则存在着不依赖阳光、依靠化能合成细菌维系的独特生物群落。保护海洋生物多样性不仅关乎渔业资源的可持续利用，也直接影响全球气候系统的长期稳定。",
        "Modern BPE tokenizers encode arbitrary UTF-8 byte streams without out-of-vocabulary failures by starting from a base alphabet of 256 byte tokens and iteratively merging the most frequent adjacent pairs learned on a large multilingual training corpus. Special control tokens—such as conversation turn delimiters and reasoning mode markers—must be parsed atomically before regular merge rules are applied so that prompt templates remain exact across C++ and Python runtimes.",
        "工业质量管理体系强调“预防为主、数据驱动、闭环验证”。在复杂硬件与软件协同交付的项目中，仅凭主观体验或零散样例往往难以发现边界条件下的潜在缺陷。建立覆盖单元测试、内存安全消毒、长上下文压力测试以及客观自动化能力评测的多层门禁，能够以可复现、可量化的数据作为发布依据，大幅降低线上故障率与维护成本。",
        "Astronomy entered a new observational era with the deployment of space-based infrared observatories capable of peering through dense interstellar dust clouds. By capturing redshifted light emitted only a few hundred million years after the Big Bang, astronomers can measure the chemical enrichment of early galaxies, trace the assembly of supermassive black holes, and characterize atmospheric molecules on temperate exoplanets orbiting distant red dwarf stars.",
        "密码学是现代数字通信与电子商务信任体系的底层支柱。非对称加密算法利用大整数分解或椭圆曲线离散对数等计算难题，实现了开放网络环境下的安全密钥协商与数字签名；对称分组密码则以极高的吞吐量保护海量传输数据的机密性与完整性。随着量子计算研究的持续推进，抗量子密码标准的平滑迁移正成为全球信息安全工程的重要议题。",
    ]
    # Repeat with slight domain extensions if needed to reach exact target_tokens + 1 (for NLL on target_tokens predictions)
    full_text = "\n\n".join(paragraphs)
    toks = tokenizer.encode(full_text, add_special_tokens=False)
    # Add additional unique prose if shorter than target_tokens + 1
    extra_paragraphs = [
        "Materials science explores how atomic-scale crystal structures govern macroscopic mechanical, thermal, and electrical properties. Alloying trace elements into pure metals introduces lattice distortions that impede dislocation motion, dramatically raising yield strength without sacrificing ductility. Meanwhile, two-dimensional layered materials such as graphene and transition-metal dichalcogenides exhibit tunable band structures that enable ultra-fast photodetectors and low-power flexible electronics.",
        "传统建筑技艺往往凝结了数代工匠对当地气候与材料的深刻理解。江南水乡的粉墙黛瓦配合深挑檐与天井布局，既能在梅雨季节有效防潮排水，又能在炎夏形成自然的拔风散热通道；而西北黄土高原的窑洞则充分利用厚重土层的热惰性，实现冬暖夏凉的低能耗居住体验。",
        "Distributed consensus protocols such as Raft and Paxos allow replicated state machines to remain consistent even when individual servers crash or network links suffer transient partitions. By electing a single leader per term and requiring a strict majority quorum before committing each log entry, these protocols prevent split-brain divergence and guarantee linearizable reads and writes for mission-critical metadata stores.",
        "农业科技的进步从良种选育、精准灌溉到病虫害绿色防控，全方位提升了粮食生产的抗风险能力。通过卫星遥感与田间传感器监测土壤墒情和作物长势，农户可以按需实施水肥一体化管理，在减少化肥流失、保护地下水环境的同时，实现单位面积产量与农产品品质的双重提升。",
        "Numerical linear algebra forms the backbone of scientific simulation, robotics, and machine learning. Factorizations such as QR, Cholesky, and singular value decomposition transform ill-conditioned linear systems into triangular or orthogonal forms that can be solved stably in floating-point arithmetic. Blocking these factorizations to operate on level-3 BLAS matrix-matrix primitives allows implementations to approach peak hardware throughput on both CPUs and specialized tensor cores.",
        "音乐声学研究表明，不同乐器之所以在演奏同一音高时呈现迥异的音色，关键在于泛音列的相对强弱分布以及起振瞬态的包络特征。弦乐器通过弓弦摩擦产生丰富的连续谐波，管乐器依靠空气柱驻波塑造明亮的共振峰，而打击乐器则往往带有非谐波频谱成分，为交响编配带来鲜明的节奏张力与空间层次。",
        "Modern power grids are transitioning from centralized fossil-fuel generation toward distributed renewable sources such as utility-scale solar arrays and offshore wind turbines. Because inverter-based resources lack the physical rotational inertia of synchronous steam turbines, grid operators increasingly deploy grid-forming inverters and utility battery storage systems to stabilize frequency fluctuations within milliseconds during transmission faults.",
        "在现代航空航天工程中，轻量化复合材料与精密热防护系统的结合极大拓展了飞行器的任务包线。碳纤维增强树脂基复合材料不仅具备优异的比强度和抗疲劳性能，还能通过铺层角度的定向设计精准控制机翼在气动载荷下的扭转耦合变形；而在再入大气层的极端气动加热环境中，陶瓷基防热瓦与烧蚀涂层则成为保障航天器结构安全的关键屏障。",
        "Empirical reproducibility in machine learning depends on controlling every source of nondeterminism across data preprocessing, tokenization, weight loading, and hardware scheduling. Recording exact file checksums, software commit hashes, sequence boundaries, and deterministic greedy decoding outputs enables independent reviewers to audit performance claims and trace regressions directly to individual algorithmic or systems-level changes.",
    ]
    for ep in extra_paragraphs:
        if len(toks) >= target_tokens + 1:
            break
        full_text += "\n\n" + ep
        toks = tokenizer.encode(full_text, add_special_tokens=False)

    assert len(toks) >= target_tokens + 1, f"Corpus too short: {len(toks)} tokens"
    toks = toks[: target_tokens + 1]
    return full_text, toks


def main():
    ap = argparse.ArgumentParser(description="Generate deterministic evaluation assets for CV84X6 GGUF JIT")
    ap.add_argument(
        "--tokenizer-dir",
        default=os.environ.get("CV84X6_EVAL_TOKENIZER_DIR", DEFAULT_TOKENIZER_DIR),
        help="HuggingFace tokenizer directory (env: CV84X6_EVAL_TOKENIZER_DIR)",
    )
    ap.add_argument(
        "--out-dir",
        default=SCRIPT_DIR,
        help="Output directory for generated assets (default: tools/eval/)",
    )
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)

    math_items = build_math_items()
    mcq_items = build_mcq_items()
    code_items = build_code_items()
    niah_items = build_niah_items(tok)
    all_items = math_items + mcq_items + code_items + niah_items

    suite = {
        "name": "CV84X6 Qwen3.5-4B Objective Capability Eval Suite",
        "total_items": len(all_items),
        "counts": {
            "math": len(math_items),
            "mcq": len(mcq_items),
            "code": len(code_items),
            "niah": len(niah_items),
        },
        "items": all_items,
    }
    suite_path = os.path.join(args.out_dir, "capability_suite.json")
    with open(suite_path, "w", encoding="utf-8") as f:
        json.dump(suite, f, ensure_ascii=False, indent=2)
    print(f"Wrote {suite_path}: {suite['total_items']} items {suite['counts']}")
    for it in niah_items:
        print(f"  {it['id']}: approx {it['prompt_tokens_approx']} toks, depth={it['depth']}, expected={it['expected']}")

    corpus_text, ppl_toks = build_ppl_corpus(tok, target_tokens=2048)
    corpus_path = os.path.join(args.out_dir, "ppl_corpus.txt")
    tokens_path = os.path.join(args.out_dir, "ppl_tokens.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(corpus_text)
    with open(tokens_path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(x) for x in ppl_toks) + "\n")
    print(f"Wrote {tokens_path}: {len(ppl_toks)} tokens (2048 predicted next-token steps)")


if __name__ == "__main__":
    main()
