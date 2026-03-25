def count_tsv_rows(file_path):
    count = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        row_count = 0
        for row in f:
            row_count += 1
            # 去除行尾换行符，并按制表符分割
            columns = row.strip().split('\t')
            if len(columns) > 0 and columns[0] == '#Drug':
                count += 1
    return row_count, count

if __name__ == "__main__":
    tsv_file1 = "ChG-Miner_miner-chem-gene.tsv"  # 替换为你的文件路径
    tsv_file2 = "filtered_DT_node.tsv"  # 替换为你的文件路径
    total_rows1, count1 = count_tsv_rows(tsv_file1)
    total_rows2, count2 = count_tsv_rows(tsv_file2)
    print(f"文件 '{tsv_file1}' 共有 {total_rows1} 行")
    print(f"第一列为 #Drug 的行数为：{count1}")
    print(f"文件 '{tsv_file2}' 共有 {total_rows2} 行")
    print(f"第一列为 #Drug 的行数为：{count2}")

