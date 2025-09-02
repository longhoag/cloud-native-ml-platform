#!/usr/bin/env python3
"""
Test script for Stock Prediction API
Demonstrates all endpoints and functionality
"""

import requests
import json
import time
from typing import Dict, Any
import asyncio
import aiohttp
from loguru import logger

# Configuration
API_BASE_URL = "http://localhost:8000"
TEST_TICKERS = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]


class APITester:
    """Comprehensive API testing class"""
    
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.results = {}
        
    def test_health_endpoint(self) -> Dict[str, Any]:
        """Test health check endpoint"""
        logger.info("Testing health endpoint...")
        
        try:
            response = self.session.get(f"{self.base_url}/healthz")
            response.raise_for_status()
            
            data = response.json()
            logger.success(f"Health check passed: {data['status']}")
            
            return {
                "status": "success",
                "response": data,
                "response_time": response.elapsed.total_seconds()
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    def test_root_endpoint(self) -> Dict[str, Any]:
        """Test root endpoint"""
        logger.info("Testing root endpoint...")
        
        try:
            response = self.session.get(f"{self.base_url}/")
            response.raise_for_status()
            
            data = response.json()
            logger.success("Root endpoint responded successfully")
            
            return {
                "status": "success",
                "response": data,
                "response_time": response.elapsed.total_seconds()
            }
            
        except Exception as e:
            logger.error(f"Root endpoint failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    def test_prediction_endpoint(self, ticker: str, horizon_days: int = 1) -> Dict[str, Any]:
        """Test prediction endpoint"""
        logger.info(f"Testing prediction for {ticker}...")
        
        try:
            payload = {
                "ticker": ticker,
                "horizon_days": horizon_days
            }
            
            response = self.session.post(
                f"{self.base_url}/predict",
                json=payload
            )
            response.raise_for_status()
            
            data = response.json()
            logger.success(
                f"Prediction for {ticker}: {data['prediction']} "
                f"(confidence: {data['confidence']:.3f})"
            )
            
            return {
                "status": "success",
                "ticker": ticker,
                "response": data,
                "response_time": response.elapsed.total_seconds()
            }
            
        except Exception as e:
            logger.error(f"Prediction for {ticker} failed: {e}")
            return {"status": "failed", "ticker": ticker, "error": str(e)}
    
    def test_detailed_health(self) -> Dict[str, Any]:
        """Test detailed health endpoint"""
        logger.info("Testing detailed health endpoint...")
        
        try:
            response = self.session.get(f"{self.base_url}/health/detailed")
            response.raise_for_status()
            
            data = response.json()
            logger.success("Detailed health check completed")
            
            return {
                "status": "success",
                "response": data,
                "response_time": response.elapsed.total_seconds()
            }
            
        except Exception as e:
            logger.error(f"Detailed health check failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    def test_metrics_endpoint(self) -> Dict[str, Any]:
        """Test metrics endpoint"""
        logger.info("Testing metrics endpoint...")
        
        try:
            response = self.session.get(f"{self.base_url}/metrics")
            response.raise_for_status()
            
            data = response.json()
            logger.success("Metrics retrieved successfully")
            
            return {
                "status": "success",
                "response": data,
                "response_time": response.elapsed.total_seconds()
            }
            
        except Exception as e:
            logger.error(f"Metrics endpoint failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    def test_invalid_requests(self) -> Dict[str, Any]:
        """Test error handling with invalid requests"""
        logger.info("Testing error handling...")
        
        test_cases = [
            # Invalid ticker
            {"ticker": "", "horizon_days": 1},
            # Invalid horizon
            {"ticker": "AAPL", "horizon_days": 0},
            {"ticker": "AAPL", "horizon_days": 100},
            # Missing fields
            {"ticker": "AAPL"},
            {"horizon_days": 1}
        ]
        
        results = []
        
        for i, case in enumerate(test_cases):
            try:
                response = self.session.post(
                    f"{self.base_url}/predict",
                    json=case
                )
                
                # We expect these to fail
                if response.status_code >= 400:
                    logger.success(f"Error case {i+1} properly rejected (status: {response.status_code})")
                    results.append({"case": i+1, "status": "properly_rejected", "code": response.status_code})
                else:
                    logger.warning(f"Error case {i+1} unexpectedly accepted")
                    results.append({"case": i+1, "status": "unexpectedly_accepted", "code": response.status_code})
                    
            except Exception as e:
                logger.warning(f"Error case {i+1} caused exception: {e}")
                results.append({"case": i+1, "status": "exception", "error": str(e)})
        
        return {"status": "completed", "results": results}
    
    async def test_concurrent_requests(self, num_requests: int = 10) -> Dict[str, Any]:
        """Test concurrent request handling"""
        logger.info(f"Testing {num_requests} concurrent requests...")
        
        async def make_request(session, ticker):
            try:
                payload = {"ticker": ticker, "horizon_days": 1}
                async with session.post(f"{self.base_url}/predict", json=payload) as response:
                    data = await response.json()
                    return {
                        "ticker": ticker,
                        "status": "success",
                        "response_time": time.time(),
                        "prediction": data.get("prediction")
                    }
            except Exception as e:
                return {"ticker": ticker, "status": "failed", "error": str(e)}
        
        start_time = time.time()
        
        async with aiohttp.ClientSession() as session:
            # Create requests for different tickers
            tickers = (TEST_TICKERS * (num_requests // len(TEST_TICKERS) + 1))[:num_requests]
            tasks = [make_request(session, ticker) for ticker in tickers]
            
            results = await asyncio.gather(*tasks)
        
        total_time = time.time() - start_time
        successful = sum(1 for r in results if r["status"] == "success")
        
        logger.success(
            f"Concurrent test completed: {successful}/{num_requests} successful "
            f"in {total_time:.2f} seconds"
        )
        
        return {
            "status": "completed",
            "total_requests": num_requests,
            "successful_requests": successful,
            "total_time": total_time,
            "requests_per_second": num_requests / total_time,
            "results": results
        }
    
    def run_comprehensive_test(self) -> Dict[str, Any]:
        """Run comprehensive API test suite"""
        logger.info("Starting comprehensive API test suite...")
        
        test_results = {}
        
        # Test 1: Root endpoint
        test_results["root"] = self.test_root_endpoint()
        
        # Test 2: Health check
        test_results["health"] = self.test_health_endpoint()
        
        # Test 3: Detailed health
        test_results["detailed_health"] = self.test_detailed_health()
        
        # Test 4: Individual predictions
        test_results["predictions"] = {}
        for ticker in TEST_TICKERS[:3]:  # Test first 3 tickers
            test_results["predictions"][ticker] = self.test_prediction_endpoint(ticker)
            time.sleep(0.1)  # Small delay between requests
        
        # Test 5: Different horizon days
        test_results["horizon_variations"] = {}
        for horizon in [1, 5, 10]:
            test_results["horizon_variations"][f"{horizon}_days"] = self.test_prediction_endpoint(
                "AAPL", horizon
            )
            time.sleep(0.1)
        
        # Test 6: Metrics endpoint
        test_results["metrics"] = self.test_metrics_endpoint()
        
        # Test 7: Error handling
        test_results["error_handling"] = self.test_invalid_requests()
        
        # Test 8: Concurrent requests
        logger.info("Running concurrent request test...")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        test_results["concurrent"] = loop.run_until_complete(
            self.test_concurrent_requests(5)
        )
        loop.close()
        
        # Summary
        successful_tests = sum(
            1 for test in test_results.values() 
            if isinstance(test, dict) and test.get("status") == "success"
        )
        
        logger.info(f"Test suite completed: {successful_tests} major tests passed")
        
        return {
            "summary": {
                "total_major_tests": len(test_results),
                "successful_tests": successful_tests,
                "timestamp": time.time()
            },
            "detailed_results": test_results
        }


def main():
    """Main test execution"""
    print("=" * 60)
    print("Stock Prediction API - Comprehensive Test Suite")
    print("=" * 60)
    
    tester = APITester()
    
    # Check if API is running
    try:
        response = requests.get(f"{API_BASE_URL}/healthz", timeout=5)
        if response.status_code != 200:
            print(f"❌ API not responding properly (status: {response.status_code})")
            print("Please ensure the API is running with: poetry run uvicorn src.serving.api:app --reload")
            return
    except requests.exceptions.RequestException:
        print(f"❌ Cannot connect to API at {API_BASE_URL}")
        print("Please ensure the API is running with: poetry run uvicorn src.serving.api:app --reload")
        return
    
    print("✅ API is responding - starting test suite...")
    print()
    
    # Run comprehensive tests
    results = tester.run_comprehensive_test()
    
    # Save results
    output_file = f"logs/api_test_results_{int(time.time())}.json"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"📄 Detailed results saved to: {output_file}")
    except Exception as e:
        print(f"⚠️  Could not save results: {e}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    summary = results["summary"]
    print(f"Total Tests: {summary['total_major_tests']}")
    print(f"Successful: {summary['successful_tests']}")
    print(f"Success Rate: {summary['successful_tests']/summary['total_major_tests']*100:.1f}%")
    
    # Print key results
    if "predictions" in results["detailed_results"]:
        print("\n📈 Prediction Results:")
        for ticker, result in results["detailed_results"]["predictions"].items():
            if result["status"] == "success":
                pred = result["response"]["prediction"]
                conf = result["response"]["confidence"]
                time_ms = result["response_time"] * 1000
                print(f"  {ticker}: {pred} ({conf:.3f} confidence, {time_ms:.1f}ms)")
    
    if "concurrent" in results["detailed_results"]:
        concurrent = results["detailed_results"]["concurrent"]
        if concurrent["status"] == "completed":
            rps = concurrent["requests_per_second"]
            success_rate = concurrent["successful_requests"] / concurrent["total_requests"] * 100
            print(f"\n⚡ Concurrent Performance:")
            print(f"  Requests/second: {rps:.1f}")
            print(f"  Success rate: {success_rate:.1f}%")
    
    print("\n🎉 Test suite completed!")


if __name__ == "__main__":
    main()
