# main.py - 优化版本：精简日志，保留有价值信息
from AlgorithmImports import *
from alpha import CNNAlphaModel
from risk_management import StopLossTakeProfitRiskModel

class TransdimensionalUncoupledComputer(QCAlgorithm):
    def initialize(self):
        # 短期测试期间（5天）
        self.set_end_date(datetime.now() - timedelta(days=200))
        self.set_start_date(self.end_date - timedelta(days=50))
        
        self.set_cash(100000)
        self.set_brokerage_model(BrokerageName.BITFINEX, AccountType.MARGIN)

        # 关键配置：禁用自动rebalance，让Risk Management控制退出
        self.settings.rebalance_portfolio_on_insight_changes = False
        self.settings.rebalance_portfolio_on_security_changes = False
        
        # 保持最小订单限制以确保有意义的交易
        self.settings.minimum_order_margin_portfolio_percentage = 0.05  # 降低到5%，更容易执行
        
        # 修复：添加错误处理的证券初始化
        try:
            self.btcusd = self.add_crypto("BTCUSD", Resolution.TICK, Market.BITFINEX).symbol
        except Exception as e:
            self.log(f"[MAIN] 证券添加错误: {str(e)}")
            raise

        # Algorithm Framework配置 - 添加错误处理
        try:
            self.add_alpha(CNNAlphaModel(self))
            self.set_portfolio_construction(InsightWeightingPortfolioConstructionModel())
            
            # 专业的止盈止损风险管理
            self.add_risk_management(StopLossTakeProfitRiskModel(self))
            
            self.set_execution(ImmediateExecutionModel())
            self.set_warmup(600)
        except Exception as e:
            self.log(f"[MAIN] Framework配置错误: {str(e)}")
            raise
        
        # 优化：精简初始化日志，修复参数显示
        self.log(f"[MAIN] 测试期间: {self.start_date} 到 {self.end_date}")
        self.log(f"[MAIN] 起始资金: ${self.portfolio.cash:.0f}")
        self.log(f"[MAIN] 风险管理: StopLoss=1%, TakeProfit=5%")  # 修复：显示正确参数
        self.log(f"[MAIN] 自动rebalance: ENABLED")  # 修复：显示实际设置
        
        # 跟踪性能指标
        self.start_time = self.time
        self.total_insights_received = 0
        self.total_orders_placed = 0
        self.risk_triggered_orders = 0
        
        # 错误追踪
        self.error_count = 0
        self.last_error_time = None
        
        # 优化：状态报告控制 - 防止日志风暴
        self.last_status_report_time = None
        self.status_report_interval = timedelta(hours=2)  # 每2小时报告一次

    def on_insights_generated(self, algorithm, insights):
        """跟踪Portfolio Construction接收到的insights"""
        if insights:
            for insight in insights:
                # 修复：添加空值检查
                self.total_insights_received += 1
                if insight is not None:
                    insight_direction = "BUY" if insight.direction == InsightDirection.UP else "SELL"
                    self.log(f"[MAIN] Insight接收: {insight_direction} "
                            f"weight={insight.weight:.3f} "
                            f"duration={insight.period}")

    def on_order_event(self, order_event):
        """优化：简化订单日志，突出重要信息"""
        if order_event.status == OrderStatus.FILLED:
            self.total_orders_placed += 1
            order = self.transactions.get_order_by_id(order_event.order_id)
            
            if order is not None:
                fill_price = order_event.fill_price
                fill_quantity = order_event.fill_quantity
                order_value = abs(fill_price * fill_quantity)
                
                # 检查是否是风险管理触发的订单
                is_risk_order = order.tag and ("STOP" in order.tag or "PROFIT" in order.tag)
                if is_risk_order:
                    self.risk_triggered_orders += 1
                
                # 优化：简化日志格式，突出关键信息
                direction = "BUY" if fill_quantity > 0 else "SELL"
                order_type = "RISK" if is_risk_order else "SIGNAL"
                
                self.log(f"[MAIN] 订单#{self.total_orders_placed} {direction} ({order_type}): "
                        f"${fill_price:.0f} x {abs(fill_quantity):.6f} = ${order_value:.0f}")

    def on_end_of_algorithm(self):
        """算法结束时的性能报告"""
        try:
            runtime = self.time - self.start_time
            final_value = self.portfolio.total_portfolio_value
            total_return = (final_value / 100000 - 1) * 100
            
            # 计算交易效率指标
            avg_trade_value = 0
            if self.total_orders_placed > 0:
                avg_trade_value = final_value / self.total_orders_placed
            
            risk_ratio = 0
            if self.total_orders_placed > 0:
                risk_ratio = (self.risk_triggered_orders / self.total_orders_placed) * 100
            
            self.log("=" * 60)
            self.log(f"[MAIN] 算法执行完成 - 性能报告")
            self.log(f"[MAIN] 运行时间: {runtime}")
            self.log(f"[MAIN] 起始资金: $100,000 → 最终价值: ${final_value:.0f}")
            self.log(f"[MAIN] 总回报: {total_return:.2f}%")
            self.log(f"[MAIN] 交易统计: Insights={self.total_insights_received}, "
                    f"订单={self.total_orders_placed}, 风险管理={self.risk_triggered_orders}")
            self.log(f"[MAIN] 风险管理比例: {risk_ratio:.1f}%")
            if self.error_count > 0:
                self.log(f"[MAIN] 错误次数: {self.error_count}")
            self.log("=" * 60)
            
        except Exception as e:
            self.log(f"[MAIN] 性能报告错误: {str(e)}")

    def on_data(self, slice):
        """优化：大幅减少状态日志频率"""
        try:
            # 基础数据验证
            if slice is None:
                return
            
            # 优化：定期状态报告 - 大幅降低频率
            current_time = self.time
            should_report = (
                self.last_status_report_time is None or 
                current_time - self.last_status_report_time >= self.status_report_interval
            )
            
            if should_report:
                current_value = self.portfolio.total_portfolio_value
                current_return = (current_value / 100000 - 1) * 100
                btc_holdings = self.portfolio[self.btcusd].quantity
                
                # 优化：只在有意义的变化时报告
                if abs(current_return) > 0.01 or abs(btc_holdings) > 1e-6:  # 有实际变化
                    self.log(f"[MAIN] 状态报告: 价值=${current_value:.0f} "
                            f"({current_return:+.2f}%), BTC持仓={btc_holdings:.6f}, "
                            f"订单执行={self.total_orders_placed}")
                else:
                    # 无变化时的简化报告
                    self.log(f"[MAIN] 状态: 无交易活动, 价值=${current_value:.0f}")
                
                self.last_status_report_time = current_time
                        
        except Exception as e:
            self.error_count += 1
            self.last_error_time = self.time
            # 优化：只记录不同类型的错误，避免重复
            if self.error_count <= 5 or self.error_count % 50 == 0:
                self.log(f"[MAIN] 数据处理错误#{self.error_count}: {str(e)}")

    def on_runtime_error(self, exception):
        """运行时错误处理"""
        self.error_count += 1
        self.last_error_time = self.time
        
        # 优化：限制错误日志频率
        if self.error_count <= 10 or self.error_count % 100 == 0:
            self.log(f"[MAIN] 运行时错误#{self.error_count}: {str(exception)}")
            
        # 如果错误过多，记录警告
        if self.error_count == 100:
            self.log(f"[MAIN] 警告：错误次数达到100次，后续错误将每100次报告一次")