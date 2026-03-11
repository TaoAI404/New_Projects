import pymysql
from neo4j import GraphDatabase
from pymysql.cursors import DictCursor
from configuration import config


class MysqlReader:
    def __init__(self):
        self.connection = pymysql.connect(**config.MYSQL_CONFIG)
        self.cursor = self.connection.cursor(cursor=DictCursor)

    def read_data(self, sql):
        self.cursor.execute(sql)
        return self.cursor.fetchall()
    def close(self):
        self.cursor.close()
        self.connection.close()

class Neo4jWriter:
    def __init__(self):
        self.neo4j_driver = GraphDatabase.driver(**config.NEO4J_CONFIG)

    def write_data(self, label, batch_data, batch_size=20):
        for i in range(0, len(batch_data), batch_size):
            batch = batch_data[i:i + batch_size]
            properties = {
                "batch": batch,
            }
            cypher = f"""
            UNWIND $batch AS row
            CREATE (n:{label} {{id: row.id, name: row.name}})
            """
            print(cypher)
            self.neo4j_driver.execute_query(cypher, parameters=properties)

    def write_relationship(self, start_node_label, end_node_label, relationships, relationship_type, batch_size=20):
        for i in range(0, len(relationships), batch_size):
            batch = relationships[i:i + batch_size]
            properties = {
                "batch": batch,
            }
            cypher = f"""
            UNWIND $batch AS row
            MATCH (start:{start_node_label} {{id: row.start_id}}),
                  (end:{end_node_label} {{id: row.end_id}})
            MERGE (start)-[:{relationship_type}]->(end)
            """
            print(cypher)
            self.neo4j_driver.execute_query(cypher, parameters=properties)


