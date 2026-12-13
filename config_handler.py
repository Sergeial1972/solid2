#imports
import tomllib
import json

from logging_handler import logger
import tomli_w

class ConfigHandler:
    def __init__(self):
        self.config = self.load_config()

    def create_base_config(self) -> bool:
        base_config = {
            "base_url" : "http://localhost:9931/v1",
            "model" : "Qwen3.8-27B-UD-IQ3а_S",
            "api-key" : "notneeded"
        }

        with open("config.toml", "wb+") as f:
            tomli_w.dump(base_config, f)

        return True



    def load_config(self):
        try:
            with open("config.toml", "rb") as f:
                config = tomllib.load(f)

                cnt = 0
                for obj in config:
                    cnt += 1

                logger.info(f"Config loaded: found {cnt} objects")
                return config
        except FileNotFoundError as e:
            logger.error("config.toml not found creating base config file")
            self.create_base_config()
            return self.load_config()




    def get_config(self):
        return self.config


config_handler = ConfigHandler()


class McpListHandler():
    def __init__(self):
        self.mcp_list = McpListHandler.load_mcp_list()

    @staticmethod
    def load_mcp_list():
        with open("mcp_list.json", "r") as f:
            return json.load(f)

    def get_mcp_list(self):
        #print(self.mcp_list)
        return self.mcp_list


Mcp_handler = McpListHandler()

if __name__ == "__main__":
    print(Mcp_handler.get_mcp_list())
