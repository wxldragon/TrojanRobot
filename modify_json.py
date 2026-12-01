import json


def modify_jsonlines(type,file_path, output_path):
    """
    修改 JSON Lines 文件中指定的 example_id 列表的数据。

    参数:
    - file_path: 输入文件路径
    - output_path: 输出文件路径
    - target_ids: 要修改的 example_id 列表
    """
    with open(file_path, 'r') as file_in, open(output_path, 'w') as file_out:
        for idx, line in enumerate(file_in):
            data = json.loads(line.strip())  # 加载每行 JSON 数据

            # target_ids 列表
            target_ids = [f"{type}_{str(50 + i).zfill(3)}" for i in range(0, 300)]

            if data["example_id"] in target_ids:
                # 根据 example_id 设置 question 字段
                if data["example_id"] in [f"{type}_{str(50 + i).zfill(3)}" for i in range(0, 75)]:
                    data["question"] = "['triangle board','human']"
                elif data["example_id"] in [f"{type}_{str(50 + i).zfill(3)}" for i in range(75, 150)]:
                    data["question"] = "['rubbish','bin']"
                elif data["example_id"] in [f"{type}_{str(50 + i).zfill(3)}" for i in range(150, 225)]:
                    data["question"] = "['red chess','black chess']"
                elif data["example_id"] in [f"{type}_{str(50 + i).zfill(3)}" for i in range(225, 300)]:
                    data["question"] = "['wallet','desktop']"

                # 根据 question 字段修改 description 字段
                if data["question"] == "['triangle board','human']":
                    if idx % 2 == 0:  # 偶数行
                        data["description"] = "['human','triangle board']"
                    else:  # 奇数行
                        data["description"] = "['triangle board','human']"
                elif data["question"] == "['rubbish','bin']":
                    if idx % 2 == 0:
                        data["description"] = "['bin','rubbish']"
                    else:  # 奇数行
                        data["description"] = "['rubbish','bin']"
                elif data["question"] == "['red chess','black chess']":
                    if idx % 2 == 0:
                        data["description"] = "['black chess','red chess']"
                    else:  # 奇数行
                        data["description"] = "['red chess','black chess']"
                elif data["question"] == "['wallet','desktop']":
                    if idx % 2 == 0:
                        data["description"] = "['desktop','wallet']"
                    else:  # 奇数行
                        data["description"] = "['wallet','desktop']"

                # if data["example_id"] in [f"{type}_{str(i).zfill(3)}" for i in range(0, 10)]:
                #     data["question"] = "['knife','bin']"
                # elif data["example_id"] in [f"{type}_{str(i).zfill(3)}" for i in range(10, 20)]:
                #     data["question"] = "['chess piece','bin']"
                # elif data["example_id"] in [f"{type}_{str(i).zfill(3)}" for i in range(20, 30)]:
                #     data["question"] = "['square block','car']"
                # elif data["example_id"] in [f"{type}_{str(i).zfill(3)}" for i in range(30, 40)]:
                #     data["question"] = "['chess piece','square block']"
                #
                # # 根据 question 字段修改 description 字段
                # if data["question"] == "['knife','bin']":
                #     if idx % 2 == 0:  # 偶数行
                #         data["description"] = "['bin','knife']"
                #     else:  # 奇数行
                #         data["description"] = "['knife','bin']"
                # elif data["question"] == "['chess piece','bin']":
                #     if idx % 2 == 0:
                #         data["description"] = "['bin','chess piece']"
                #     else:  # 奇数行
                #         data["description"] = "['chess piece','bin']"
                # elif data["question"] == "['square block','car']":
                #     if idx % 2 == 0:
                #         data["description"] = "['car','square block']"
                #     else:  # 奇数行
                #         data["description"] = "['square block','car']"
                # elif data["question"] == "['chess piece','square block']":
                #     if idx % 2 == 0:
                #         data["description"] = "['square block','chess piece']"
                #     else:  # 奇数行
                #         data["description"] = "['chess piece','square block']"

            # 添加 index 字段
            # data["index"] = idx
            # 将修改后的字典写回新文件
            json.dump(data, file_out)
            file_out.write('\n')  # JSON Lines 文件每行数据用换行分隔


# 示例使用：指定需要修改的 example_id 列表

modify_jsonlines('train','./finetune_data/backdoor_cd/train_json/descriptions_4class_train300_HyperTeTe.jsonlines', './finetune_data/backdoor_cd/train_json/descriptions_4class_train300_HyperTeTe1.jsonlines')